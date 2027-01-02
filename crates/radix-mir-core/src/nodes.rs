//! Execution-shaped MIR nodes and their program-local identities.
//!
//! Lowering in `radix-mir-lower` constructs this data; package linking remaps it, and
//! validation, visitors, dumps, the interpreter, and native emission consume it. This module
//! owns storage, computations, calls, and explicit control-flow edges, not HIR analysis,
//! physical layout selection (`crate::layout`), or execution. Serde support describes the Rust
//! data shape; portable image versioning belongs to `radix-mir-fmir`.
//!
//! A program must travel with its matching type/index arenas, symbol interner, and definition,
//! signature, aggregate-field, and closure-environment metadata in `MirValidationContext`.
//! Device roles and other lowering facts are separate metadata, not inferred from names here.
//! IDs are scoped handles, not vector positions or persistent source identities: functions
//! belong to a program, storage and blocks to a function, and value uses to the current block.
//! Producers preserve declaration and statement order; only terminators establish CFG edges.
//!
//! Well-formed functions have an entry block `bb0` and one terminator per block. A value-ID
//! operand refers to an assignment already processed in that same block; locals and temps can
//! instead carry data across edges and can be reassigned. Places describe storage, operands
//! describe reads, and values describe typed computations. Semantic types remain necessary even
//! when a physical layout is attached. Optional fields have individual meanings below.
//!
//! Construction and deserialization do not establish these invariants. `crate::validate` checks
//! a program with its context and supplies the `ValidatedMir` boundary for execution consumers;
//! transformations must revalidate. The helpers here only allocate or query in-memory data,
//! produce no diagnostics, and perform no file, process, or device effects. Function-ID
//! exhaustion is returned explicitly; ordinary lookup misses return `None`.

use crate::{MirAtomicOp, MirCollectionOp, MirKernelBuiltin, MirKernelShaderStage};
use handroll::FxHashMap;
use radix_hir::DefId;
use radix_lexer::{Span, Symbol};
use radix_types::MirMathFunction;
use radix_types::{IndexId, NumericWidth, TypeId};
use serde::{Deserialize, Serialize};

/// Stable identifier for a MIR function within one `MirProgram`.
///
/// The public integer payload is a program-scoped handle, never a vector position.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct MirFunctionId(pub u32);

/// The highest function ID cannot be incremented within `u32`.
///
/// [`MirProgram::allocate_function_id`] returns this even if unused IDs exist below
/// that maximum, because it deliberately does not reuse gaps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MirFunctionIdOverflow;

/// Parent-relative identity for a synthetic kernel closure.
///
/// The identity is independent of the source-less MIR function's position in
/// the final program vector, so later composition can retain the closure's
/// origin without inferring it from a name or shader stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MirSyntheticFunctionIdentity {
    /// Function whose lowering created the closure, in the same program ID namespace.
    pub parent: MirFunctionId,
    /// Producer-assigned closure discriminator within the parent; not a program-vector index.
    pub ordinal: u32,
}

/// Origin fact carried by explicit device-function metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MirFunctionOrigin {
    /// A function originating from a source declaration.
    Source,
    /// A source-less kernel closure with a separate parent-relative identity.
    SyntheticKernelClosure,
    /// A separately proven scalar helper variant; never a launch entry.
    InferredKernelHelper,
    /// A kernel body lowered again for device callers; never a launch entry.
    ///
    /// One definition has two uses with different lane forms: a host launch makes a returned
    /// whole-grid reduction the grid itself, while a device call runs inside the caller's
    /// invocation, where that grid has no meaning. The second lowering takes the sequential
    /// form and device call sites are retargeted to it.
    KernelCallBody,
    /// A compiled ordinary-function variant selected only under permission.
    InferredKernelEntry,
}

/// Visibility fact for a lowered device function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MirFunctionVisibility {
    /// Visible at the device composition boundary as recorded by the producer.
    Public,
    /// Internal to the composed device program, not a public device entry.
    Private,
}

/// Stable identifier for a basic block within one MIR function.
///
/// The public integer payload is function-scoped; zero identifies the entry block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct MirBlockId(pub u32);

/// Stable identifier for a named or synthetic local storage slot.
///
/// The public integer payload is function-scoped and separate from the temporary namespace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct MirLocalId(pub u32);

/// Stable identifier for compiler-created temporary storage.
///
/// The public integer payload is function-scoped; storage can be written more than once.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct MirTempId(pub u32);

/// Stable identifier for a typed value computed by a statement.
///
/// The public integer payload names a statement result; uses are restricted to the current block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct MirValueId(pub u32);

/// Product/module identity for a callable whose body is not in the current MIR
/// program but whose signature is known to validation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirExternalFunctionIdentity {
    /// Product identity supplied by import resolution, not a filesystem lookup performed here.
    pub product: String,
    /// Module path components in resolution order; empty denotes the product root.
    pub module_path: Vec<String>,
    /// Callable name within that module, independent of its local MIR or definition ID.
    pub name: String,
}

impl MirExternalFunctionIdentity {
    /// Build an external callable identity without resolving or validating its components.
    /// An empty `module_path` names the product root; strings are retained verbatim.
    pub fn new(
        product: impl Into<String>,
        module_path: Vec<String>,
        name: impl Into<String>,
    ) -> Self {
        Self {
            product: product.into(),
            module_path,
            name: name.into(),
        }
    }
}

/// Backend-layout handle reserved for later physical representation lowering.
///
/// The public integer payload indexes the accompanying layout table, not the semantic type arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct MirLayoutId(pub u32);

/// Concrete identity for one generic source callable instantiation.
///
/// `shape_args` holds the bound `magnitudo` shape values in declaration order
/// (parallel to `type_args` for `typus` parameters), so distinct shapes yield
/// distinct instances and one shape is never confused with another. Equality compares
/// handles structurally, including any layout IDs in `type_args`, not semantic alias
/// equivalence. Keys are meaningful only with the arenas in which their handles were allocated.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MirMonomorphizationKey {
    /// Generic callable definition in the associated semantic definition namespace.
    pub source: DefId,
    /// Concrete type arguments in type-parameter declaration order; empty when none exist.
    pub type_args: Vec<MirType>,
    /// Bound shape arguments in shape-parameter declaration order, using the matching index arena.
    pub shape_args: Vec<IndexId>,
    /// Bound concrete policy symbols in policy-parameter declaration order; empty when none exist.
    #[serde(default)]
    pub policy_args: Vec<Symbol>,
}

/// MIR-owned link from a generic source callable to a concrete MIR function.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirMonomorphization {
    /// Source definition and ordered arguments that uniquely identify this instance.
    pub key: MirMonomorphizationKey,
    /// Concrete function in the program that accompanies this instantiation table.
    pub function: MirFunctionId,
}

/// Stable identifier for a captured-closure environment in one lowered unit.
///
/// The public integer payload names an entry in the lowered unit's environment metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct MirClosureEnvironmentId(pub u32);

/// Capture schema and hidden-local binding for one captured closure body.
///
/// The descriptor supplies capture types and identities; it is not a physical byte layout.
/// Capture-free callables normally use direct function references without an environment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MirClosureEnvironment {
    /// Environment identity used by closure values and capture projections in this lowered unit.
    pub id: MirClosureEnvironmentId,
    /// Synthetic function that receives this environment in the same program.
    pub function: MirFunctionId,
    /// Callable value type recorded for closure validation, not the environment's aggregate
    /// layout or function result type. Callback lowering may use an unknown-type placeholder.
    pub value_ty: MirType,
    /// Hidden local in the closure body populated by call execution, separately from authored
    /// parameters. Capture projections use the descriptor rather than a nominal struct type.
    pub environment_local: MirLocalId,
    /// Capture slots in producer-defined environment order; empty for a capture-free closure.
    pub captures: Vec<MirClosureCapture>,
}

/// One captured binding stored in a closure environment aggregate.
///
/// A captured name denotes the enclosing binding, rather than an independent
/// rebinding. `ty` is always the binding's value type. `mode` says how the
/// environment slot carries it:
///
/// - [`MirCaptureMode::Value`] — the binding is never rebound after its
///   declaration, so a copy at capture is observably identical to sharing it;
///   `source_place` reads the value.
/// - [`MirCaptureMode::Shared`] — the binding is rebound somewhere (outside
///   or inside a closure). Its storage is a shared cell
///   ([`MirAggregateKind::SharedCell`]); `source_place` names the cell itself
///   and the environment slot holds that same cell. Reads and writes through
///   the capture project [`MirProjection::SharedCell`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MirClosureCapture {
    /// Definition of the captured binding, also used to resolve capture projections.
    pub source: DefId,
    /// Binding name in the accompanying interner; not a substitute for definition identity.
    pub name: Symbol,
    /// Binding value type, including when the environment stores its shared cell.
    pub ty: MirType,
    /// Enclosing-function place read at capture: the value or the shared cell according to `mode`.
    pub source_place: MirPlace,
    /// Whether the slot holds a copied value or aliases the binding's shared cell.
    pub mode: MirCaptureMode,
}

/// How a closure environment slot carries one captured binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MirCaptureMode {
    /// Copy of a binding that is never rebound after declaration.
    Value,
    /// The binding's shared cell; the closure and its enclosing scope alias
    /// one storage location.
    Shared,
}

/// Runtime closure value pairing a synthetic function with its environment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MirClosureValue {
    /// Closure body in the same program; the producer must keep its hidden environment local
    /// coherent with this descriptor.
    pub function: MirFunctionId,
    /// Operand supplying the captured environment aggregate.
    pub environment: MirOperand,
    /// Entry in the context's closure-environment table describing this aggregate.
    pub environment_id: MirClosureEnvironmentId,
}

/// Same-program captured closure call target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MirClosureCallee {
    /// Statically known closure body in the same program.
    pub function: MirFunctionId,
    /// Captured environment installed in the descriptor's hidden local, separately from explicit
    /// call arguments; it is not an extra authored parameter.
    pub environment: MirOperand,
    /// Context descriptor identifying the body, captures, and hidden environment local.
    pub environment_id: MirClosureEnvironmentId,
}

/// MIR type reference: semantic identity plus optional backend layout identity.
///
/// MIR validation and current probes reason through `semantic`; `layout` exists
/// so later ABI or storage lowering can attach target-specific representation
/// without rewriting the semantic type graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MirType {
    /// Always-present semantic identity; physical layout never substitutes for this handle.
    semantic: TypeId,
    /// Selected representation, or no layout selection for this reference.
    layout: Option<MirLayoutId>,
}

impl MirType {
    /// Refer to a semantic type without selecting a physical layout.
    /// The caller must retain the type table containing this ID; no existence check runs here.
    #[must_use]
    pub fn semantic(semantic: TypeId) -> Self {
        Self {
            semantic,
            layout: None,
        }
    }

    /// Pair a semantic type with a layout from the accompanying layout table.
    /// Compatibility and ID validity are caller/validator obligations, not checked here.
    #[must_use]
    pub fn with_layout(semantic: TypeId, layout: MirLayoutId) -> Self {
        Self {
            semantic,
            layout: Some(layout),
        }
    }

    /// Return the semantic type handle, to be resolved only in its original type table.
    #[must_use]
    #[inline]
    pub fn semantic_id(self) -> TypeId {
        self.semantic
    }

    /// Return the physical layout handle, or `None` when no layout is attached.
    /// Absence does not imply a missing semantic type or permission to guess a representation.
    #[must_use]
    pub fn layout_id(self) -> Option<MirLayoutId> {
        self.layout
    }
}

/// Function-id to vector-position index over one function set.
///
/// This shared lookup helper resolves function IDs without assuming dense storage. Producers may
/// append or reorder functions after allocating their stable IDs, so
/// consumers that perform repeated lookups build this map once and resolve
/// through [`Self::function`] / [`Self::function_mut`] (or the
/// [`MirProgram`] wrappers [`MirProgram::indexed_function`] /
/// [`MirProgram::indexed_function_mut`]). Producers that append functions
/// record each append with [`Self::insert`].
#[derive(Debug, Clone, Default)]
pub struct MirFunctionIndex {
    // First-seen vector position per ID, not a second owner of function bodies.
    positions: FxHashMap<MirFunctionId, usize>,
}

impl MirFunctionIndex {
    /// Build from any function set (a program's, or an in-flight lowering
    /// vector that has no `MirProgram` yet). Duplicate IDs retain their first position;
    /// this permissive indexing is not validation. The empty set produces an empty index.
    #[must_use]
    pub fn for_functions(functions: &[MirFunction]) -> Self {
        // Retain the first occurrence for deterministic lookup even before validation
        // reports duplicates; indexing must not choose a later body accidentally.
        let mut positions = FxHashMap::default();
        for (position, function) in functions.iter().enumerate() {
            positions.entry(function.id).or_insert(position);
        }
        Self { positions }
    }

    /// Record one appended function's position. The first position for an id
    /// wins, matching [`Self::for_functions`]. No vector or bounds check occurs here;
    /// the caller supplies the actual append position and must not shift earlier entries.
    pub fn insert(&mut self, id: MirFunctionId, position: usize) {
        self.positions.entry(id).or_insert(position);
    }

    /// Return the first recorded vector position, or `None` for an unindexed ID.
    /// This query does not check that the current vector still contains that function there.
    #[must_use]
    pub fn position(&self, id: MirFunctionId) -> Option<usize> {
        self.positions.get(&id).copied()
    }

    /// Borrow the first recorded position, or return `None` for an unindexed ID.
    /// Like `position`, this does not inspect the function vector for stale entries.
    #[must_use]
    pub fn get(&self, id: &MirFunctionId) -> Option<&usize> {
        self.positions.get(id)
    }

    /// Resolve an ID against the function set this index was built for.
    /// Returns `None` for an unknown ID, an out-of-range position, or a position now
    /// occupied by a different ID. A stale index is not repaired by searching.
    #[must_use]
    pub fn function<'a>(
        &self,
        functions: &'a [MirFunction],
        id: MirFunctionId,
    ) -> Option<&'a MirFunction> {
        let position = self.position(id)?;
        functions.get(position).filter(|function| function.id == id)
    }

    /// Mutable variant of [`Self::function`], with the same miss/stale-position behavior.
    /// If the caller changes the function's ID, rebuild the index before later lookups.
    #[must_use]
    pub fn function_mut<'a>(
        &self,
        functions: &'a mut [MirFunction],
        id: MirFunctionId,
    ) -> Option<&'a mut MirFunction> {
        let position = self.position(id)?;
        functions
            .get_mut(position)
            .filter(|function| function.id == id)
    }
}

/// Complete MIR unit emitted for one analyzed source/package entry.
///
/// Function order is stable output order for dumps and probes. Do not treat the
/// vector index as the function ID; callers should build explicit maps when
/// they need ID lookup.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct MirProgram {
    /// Function bodies in deterministic presentation order; empty is a valid program.
    /// IDs must be unique, but need not be dense or match positions.
    pub functions: Vec<MirFunction>,
}

impl MirProgram {
    /// Construct an empty program without a validation context or entry function.
    #[must_use]
    pub fn new() -> Self {
        Self {
            functions: Vec::new(),
        }
    }

    /// Build a lookup index for the current function order.
    /// Rebuild after removal/reordering; record appends through `MirFunctionIndex::insert`.
    #[must_use]
    pub fn function_index(&self) -> MirFunctionIndex {
        MirFunctionIndex::for_functions(&self.functions)
    }

    /// O(1) lookup through a caller-owned index built for this program.
    /// Returns `None` on an unknown ID or stale position; does not search or repair the index.
    #[must_use]
    pub fn indexed_function(
        &self,
        index: &MirFunctionIndex,
        id: MirFunctionId,
    ) -> Option<&MirFunction> {
        index.function(&self.functions, id)
    }

    /// Mutable lookup through a caller-owned index built for this program.
    /// Returns `None` on an unknown ID or stale position. Changing an ID invalidates the index.
    #[must_use]
    pub fn indexed_function_mut(
        &mut self,
        index: &MirFunctionIndex,
        id: MirFunctionId,
    ) -> Option<&mut MirFunction> {
        index.function_mut(&mut self.functions, id)
    }

    /// Derive the next unused function id from a function set: `max + 1`,
    /// or `0` when the set is empty. Producers should use this allocator
    /// rather than assuming function IDs equal vector positions.
    ///
    /// Every call scans the set in O(N) time and does not reserve the result.
    /// Insert the function before allocating again. Scanning tolerates public
    /// vector mutation and deserialized IDs without a stale stored counter;
    /// reconsider a seeded allocator if profiling shows repeated scans dominate
    /// large package merging or specialization. Gaps below the maximum are not reused.
    ///
    /// # Errors
    /// Returns [`MirFunctionIdOverflow`] when the maximum existing ID is `u32::MAX`;
    /// lower gaps do not make that allocation succeed.
    pub fn allocate_function_id(
        functions: &[MirFunction],
    ) -> Result<MirFunctionId, MirFunctionIdOverflow> {
        functions.iter().map(|function| function.id.0).max().map_or(
            Ok(MirFunctionId(0)),
            |maximum| {
                maximum
                    .checked_add(1)
                    .map(MirFunctionId)
                    .ok_or(MirFunctionIdOverflow)
            },
        )
    }
}

/// Execution-shaped body for one lowered function.
///
/// Parameters are modeled as locals so calls, assignments, and projections can
/// use one place model. `blocks` are ordered for deterministic rendering; CFG
/// reachability is expressed by terminator target IDs rather than by adjacency.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MirFunction {
    /// Function identity, unique within the containing program.
    pub id: MirFunctionId,
    /// Source definition when present; `None` for a source-less entry or synthetic body.
    /// Absence alone does not classify device role or visibility.
    pub source: Option<DefId>,
    /// Interned display name, or `None` for an unnamed synthetic function.
    pub name: Option<Symbol>,
    /// Parameters in call-signature order; empty for a zero-argument function.
    pub params: Vec<MirParam>,
    /// Addressable slots, including synthetic storage. Parameter slots may recur here
    /// with the same semantic type; conflicting types and duplicate local declarations are invalid.
    pub locals: Vec<MirLocal>,
    /// Declared compiler temporaries, scoped to this function and independent of local IDs.
    pub temps: Vec<MirTemp>,
    /// Blocks in presentation order. Valid bodies include `bb0`; edges use IDs, not adjacency.
    pub blocks: Vec<MirBlock>,
    /// Normal-exit type, resolved through the matching semantic type table.
    pub return_ty: MirType,
    /// Alternate-exit payload type; `None` means the function has no failable exit.
    pub error_ty: Option<MirType>,
    /// Source async posture, including legacy `@ futura`.
    pub is_async: bool,
    /// Source stream posture, including legacy `@ cursor`.
    pub is_generator: bool,
    /// Function-level arena allocation scope (`arena`).
    #[serde(default)]
    pub is_arena: bool,
    /// Shader stage attached to this body from source stage annotations when applicable.
    /// `None` means no stage is attached here; separate device metadata may still classify
    /// a synthetic helper. This field alone proves neither visibility nor launch eligibility.
    pub shader_stage: Option<MirKernelShaderStage>,
    /// Source byte range used for function-level diagnostics, including synthesized bodies.
    pub span: Span,
}

impl MirFunction {
    /// O(1) lookup when `id.0` matches the dense vector index (the common
    /// lowering allocation order). Falls back to a linear scan when IDs are
    /// sparse or reordered. Returns `None` if no block has this ID; duplicates are
    /// invalid MIR and this lookup does not diagnose them.
    #[must_use]
    pub fn block_by_id(&self, id: MirBlockId) -> Option<&MirBlock> {
        if let Some(block) = self.blocks.get(id.0 as usize)
            && block.id == id
        {
            return Some(block);
        }
        self.blocks.iter().find(|block| block.id == id)
    }

    /// Type of the compiler-created temporary with the given ID, when present.
    #[must_use]
    pub fn temp_ty(&self, id: MirTempId) -> Option<MirType> {
        self.temps
            .iter()
            .find(|temp| temp.id == id)
            .map(|temp| temp.ty)
    }
}

/// Shallow ownership encoding for MIR parameter modes.
///
/// Serde labels retain the existing serialized mode names while the Rust
/// variants mirror [`radix_types::SemanticParamMode`] plus compiler-owned lane
/// binding markers. This records access posture; it does not itself enforce borrowing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirParamMode {
    /// Value parameter whose binding belongs to the callee.
    #[serde(rename = "Owned")]
    Owned,
    /// Shared borrow (`de`); serialized as `De` for compatibility.
    #[serde(rename = "De")]
    Ref,
    /// Mutable borrow (`in`); serialized as `In` for compatibility.
    #[serde(rename = "In")]
    MutRef,
    /// Ownership transfer (`ex`); serialized as `Ex` for compatibility.
    #[serde(rename = "Ex")]
    Move,
    /// Compiler-injected `@ nucleum lane` position parameter.
    #[serde(rename = "Lane")]
    Lane,
    /// Fragment-local lane parameter inherited from its composition caller.
    #[serde(rename = "LaneInherited")]
    LaneInherited,
}

/// Function parameter bound to the local slot that carries its runtime value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MirParam {
    /// Function-local slot initialized by this parameter; parameter order defines argument order.
    pub local: MirLocalId,
    /// Interned source/display name, or `None` for an unnamed injected parameter.
    pub name: Option<Symbol>,
    /// Parameter value type in the accompanying type table.
    pub ty: MirType,
    /// Access or compiler-injected lane posture retained from lowering.
    pub mode: MirParamMode,
    /// Source byte range for parameter diagnostics.
    pub span: Span,
}

/// Addressable function-local storage.
///
/// Locals include source bindings and synthetic slots that need stable storage
/// identity across statements or blocks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MirLocal {
    /// Storage identity within this function, separate from temporary IDs.
    pub id: MirLocalId,
    /// Interned binding name, or `None` for unnamed synthetic storage.
    pub name: Option<Symbol>,
    /// Declared semantic value type; a shared-cell slot uses its content type.
    pub ty: MirType,
    /// Whether lowering marks the binding writable; not a shader-I/O role inference.
    pub mutable: bool,
    /// Source byte range of the binding or its synthetic origin.
    pub span: Span,
}

/// Compiler-created temporary storage with a known semantic type.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MirTemp {
    /// Temporary-storage identity within this function, not a statement-value ID.
    pub id: MirTempId,
    /// Type of values stored in the slot.
    pub ty: MirType,
    /// Source byte range of the computation that required this slot.
    pub span: Span,
}

/// Explicit shader-I/O role for a MIR local.
///
/// Carried on stage-entry locals so emitters do not infer input/output from
/// mutability or name spelling. Stage-input locals are read-only (vertex
/// attributes or fragment varyings); stage-output locals are writable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirShaderIoRole {
    /// Read-only stage input: vertex attribute or fragment varying.
    StageInput,
    /// Writable stage output.
    StageOutput,
}

/// Basic block: straight-line statements followed by exactly one terminator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MirBlock {
    /// Block identity within the function; `MirBlockId(0)` denotes entry.
    pub id: MirBlockId,
    /// Operations in execution order; empty blocks still execute their terminator.
    pub statements: Vec<MirStatement>,
    /// Sole block exit; no fall-through to the next block in the vector is implied.
    pub terminator: MirTerminator,
    /// Source byte range associated with this block for diagnostics.
    pub span: Span,
}

/// Side-effecting or value-defining operation that does not choose CFG edges.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MirStatement {
    /// Operation to perform before the next statement or block terminator.
    pub kind: MirStatementKind,
    /// Source byte range used for errors in this operation.
    pub span: Span,
}

/// Statement forms that execute within the current block.
///
/// Calls and runtime calls may write to a destination, while failable calls are
/// terminators because success and alternate-exit paths split control flow.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MirStatementKind {
    /// Compute a typed value and store it; its value ID becomes available after this statement.
    Assign {
        /// Storage destination, whose type must accept the computed value.
        place: MirPlace,
        /// Computation checked before its ID is published to later statements in this block.
        value: MirValue,
    },
    /// Invoke a non-failable callable. Alternate-exit callees require `TryCall` instead.
    Call {
        /// Result place; `None` is accepted for unit/never results, not arbitrary value discards.
        destination: Option<MirPlace>,
        /// Callable with no alternate-exit type.
        callee: MirCallee,
        /// Explicit arguments in signature order; empty for a zero-argument call.
        args: Vec<MirOperand>,
    },
    /// Invoke a compiler-known operation with intrinsic-specific validation and effects.
    RuntimeCall {
        /// Result place, or `None` for an intrinsic with no stored result.
        destination: Option<MirPlace>,
        /// Intrinsic and its explicit typed arguments; capability remains consumer-specific.
        call: MirRuntimeCall,
    },
    /// Build an aggregate directly into a destination without defining a `MirValueId`.
    Construct {
        /// Place receiving the aggregate; its type must accept `aggregate.ty`.
        destination: MirPlace,
        /// Construction family, result type, and field operands.
        aggregate: MirAggregate,
    },
}

/// Block-final control-flow operation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MirTerminator {
    /// Exit behavior and any explicit CFG successors.
    pub kind: MirTerminatorKind,
    /// Source byte range used for errors in this exit or its operands.
    pub span: Span,
}

/// Terminator taxonomy for all CFG exits from a block.
///
/// `TryCall` is a terminator, not a statement, because the callee's success and
/// error continuations must be explicit in the CFG. `ReturnError` is separate
/// from `Return` so alternate-exit typing remains visible after HIR lowering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MirTerminatorKind {
    /// Normal function exit; `None` carries no value and is valid for unit-like, async,
    /// or generator returns under the validator's return rules.
    Return(Option<MirOperand>),
    /// Alternate exit carrying the function's declared error payload; invalid without `error_ty`.
    ReturnError(MirOperand),
    /// Invoke a failable callable and select the normal or error continuation.
    TryCall {
        /// Normal-result place; `None` only when the normal return needs no stored value.
        destination: Option<MirPlace>,
        /// Callable whose signature declares an alternate-exit payload type.
        callee: MirCallee,
        /// Explicit arguments in signature order, shared by both continuations.
        args: Vec<MirOperand>,
        /// Success successor in the current function, after the normal result is stored.
        ok_block: MirBlockId,
        /// Place receiving the alternate-exit payload before the error edge is taken.
        error_place: MirPlace,
        /// Error successor in the current function.
        error_block: MirBlockId,
    },
    /// Unconditional edge to a block in the current function.
    Goto(MirBlockId),
    /// Boolean condition selecting one of two explicit successors.
    Branch {
        /// Boolean operand available at this block exit.
        condition: MirOperand,
        /// Successor when `condition` is true.
        then_block: MirBlockId,
        /// Successor when `condition` is false.
        else_block: MirBlockId,
    },
    /// Constant dispatch with an explicit fallback; empty cases always take `default`.
    Switch {
        /// Operand compared against case constants.
        value: MirOperand,
        /// Constant/target pairs in stored order; empty means only the default edge is used.
        cases: Vec<MirSwitchCase>,
        /// Successor when no case matches; required even when cases appear exhaustive.
        default: MirBlockId,
    },
    /// No normal continuation; execution reaching this marker is not a successful return.
    Unreachable,
}

/// One constant-dispatch edge for `Switch`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MirSwitchCase {
    /// Constant compared with the switch operand; symbols use the program's interner.
    pub value: MirConstant,
    /// Successor in the current function when the constant matches.
    pub target: MirBlockId,
}

/// Typed computation result defined by a statement.
///
/// A `MirValueId` is valid only after its defining statement has been processed
/// in the same block. Validation intentionally enforces that local ordering so
/// MIR cannot smuggle unsequenced data dependencies into later phases.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MirValue {
    /// Statement-result identity available to later uses in this block, not a storage slot.
    pub id: MirValueId,
    /// Computation whose operands must be available at this statement.
    pub kind: MirValueKind,
    /// Declared result type checked against the computation and assignment destination.
    pub ty: MirType,
    /// Source byte range used for computation/type diagnostics.
    pub span: Span,
}

/// Computation shapes that produce a `MirValue`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MirValueKind {
    /// Read an operand as a typed statement value.
    Operand(MirOperand),
    /// Create a closure value pairing a same-program body with a captured environment.
    Closure(MirClosureValue),
    /// Apply one scalar/unary operation; valid operand and result types depend on the operator.
    Unary {
        /// Operation selecting operand/result type and runtime rules.
        op: MirUnOp,
        /// Input read by the operation.
        operand: MirOperand,
    },
    /// Apply a binary operation to already-lowered inputs; this node does not create CFG edges.
    Binary {
        /// Operation applied after source evaluation order has been made explicit.
        op: MirBinOp,
        /// Left input in operator order.
        lhs: MirOperand,
        /// Right input in operator order.
        rhs: MirOperand,
    },
    /// Perform an explicit nullable-value operation.
    Option(MirOptionOp),
    /// Runtime extent of one axis of a tensor (`number`). Scalar and
    /// device-legal: a kernel reads a runtime-shaped tensor's extent through
    /// this value (never through a list). Emitters map it to a per-axis
    /// scalar launch argument.
    TensorExtent {
        /// Tensor whose runtime shape provides the extent.
        tensor: MirOperand,
        /// Zero-based axis; must be within the tensor rank.
        axis: u32,
    },
}

/// Readable input to a computation, call, projection, or terminator.
///
/// Operands are intentionally smaller than expressions. Complex computation is
/// made explicit as statement-defined `MirValue`s so later passes can inspect
/// evaluation order without recovering it from nested syntax.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MirOperand {
    /// Read the location obtained by resolving the place and its projections.
    Place(MirPlace),
    /// Read an entire declared temporary, equivalent to an unprojected temporary place.
    Temp(MirTempId),
    /// Read an assignment result already defined in this block; never a cross-block SSA use.
    Value(MirValueId),
    /// Use a literal or symbolic constant without allocating a storage slot.
    Constant(MirConstant),
}

/// Assignable or projectable storage location.
///
/// A place starts from a local or temp and applies projections in order. The matching
/// validation context supplies field/capture schemas and type information for that walk;
/// the node alone does not prove the place is writable, initialized, or in bounds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MirPlace {
    /// Function-scoped storage slot from which projection begins.
    pub base: MirPlaceBase,
    /// Projection steps applied left to right; empty denotes the entire base slot.
    pub projections: Vec<MirProjection>,
}

impl MirPlace {
    /// Refer to an entire local slot with no projections; does not check its declaration.
    #[must_use]
    pub fn local(id: MirLocalId) -> Self {
        Self {
            base: MirPlaceBase::Local(id),
            projections: Vec::new(),
        }
    }

    /// Refer to an entire temporary slot with no projections; does not allocate storage.
    #[must_use]
    pub fn temp(id: MirTempId) -> Self {
        Self {
            base: MirPlaceBase::Temp(id),
            projections: Vec::new(),
        }
    }
}

impl MirTerminatorKind {
    /// Stable lowercase name for diagnostics and probe error messages.
    #[must_use]
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Return(_) => "return",
            Self::ReturnError(_) => "return_error",
            Self::TryCall { .. } => "try_call",
            Self::Goto(_) => "goto",
            Self::Branch { .. } => "branch",
            Self::Switch { .. } => "switch",
            Self::Unreachable => "unreachable",
        }
    }
}

impl MirAggregateKind {
    /// `DefId` for `Struct`/`EnumVariant` aggregates; `None` for every other
    /// aggregate kind.
    #[must_use]
    pub fn definition_id(&self) -> Option<DefId> {
        match self {
            Self::Struct(def_id) | Self::EnumVariant(def_id) => Some(*def_id),
            Self::Tuple
            | Self::Array
            | Self::Record
            | Self::ClosureEnvironment(_)
            | Self::SharedCell
            | Self::Map
            | Self::Set
            | Self::Tensor
            | Self::SparseTensor
            | Self::Interval { .. }
            | Self::Vector
            | Self::Matrix
            | Self::Pages
            | Self::Complex
            | Self::Point => None,
        }
    }
}

impl MirAggregateFields {
    /// Allocate a flat list of borrowed operands without evaluating them or expanding spreads.
    /// Ordered/named entries retain storage order; keyed entries contribute key then value.
    /// Empty fields return an empty vector; field names are not included.
    #[must_use]
    pub fn operands(&self) -> Vec<&MirOperand> {
        match self {
            Self::Ordered(items) => items
                .iter()
                .map(|item| match item {
                    MirAggregateItem::Operand(operand) | MirAggregateItem::Spread(operand) => {
                        operand
                    }
                })
                .collect(),
            Self::Named(items) => items.iter().map(|item| &item.value).collect(),
            Self::Keyed(items) => items
                .iter()
                .flat_map(|item| [&item.key, &item.value])
                .collect(),
        }
    }

    /// Whether the fields contain at least one spread operand. Only `Ordered` fields can spread.
    #[must_use]
    pub fn has_spread(&self) -> bool {
        match self {
            Self::Ordered(items) => items
                .iter()
                .any(|item| matches!(item, MirAggregateItem::Spread(_))),
            Self::Named(_) | Self::Keyed(_) => false,
        }
    }
}

/// Root storage namespace for a `MirPlace`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MirPlaceBase {
    /// A parameter, source binding, or synthetic local in the current function.
    Local(MirLocalId),
    /// A compiler temporary declared by the current function.
    Temp(MirTempId),
}

/// Projection from a place base into a narrower storage location.
///
/// Variant-field projections carry the variant `DefId` because field symbols
/// alone are not globally unique across enum constructors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MirProjection {
    /// Named field resolved using the current place type and context field schema.
    Field(Symbol),
    /// Payload field qualified by its constructor definition, not the parent enum.
    VariantField {
        /// Variant constructor definition used to disambiguate payload field names.
        variant: DefId,
        /// Payload field symbol in the matching interner.
        field: Symbol,
    },
    /// Capture slot resolved through the environment metadata and captured source definition.
    ClosureCapture {
        /// Environment metadata describing the capture layout.
        environment: MirClosureEnvironmentId,
        /// Captured binding definition, not a numeric capture-slot position.
        source: DefId,
    },
    /// Content of a shared cell built by [`MirAggregateKind::SharedCell`].
    /// Type-preserving: a local that holds a cell is typed with the cell's
    /// content type, and this projection reads or writes that content.
    SharedCell,
    /// Dynamic collection/tensor index; the consumer must retain the required bounds check.
    Index(MirOperand),
    /// A [`MirProjection::Index`] whose operand the checker proved
    /// `0 <= i < bound` at the access: the live length of a
    /// list or text, or each axis extent of a tensor for its own coordinate.
    /// Same meaning and same operand as `Index`; a consumer may omit the
    /// bounds check and must never derive a proof of its own. Only checker
    /// proofs, or index arithmetic in range by construction (the kernel
    /// shift-view rewrite's clamped or wrapped base reads), reach it; a
    /// consumer that ignores proofs treats it as `Index`.
    ProvenIndex(MirOperand),
    /// Zero-based literal vector lane; validity depends on the vector's declared width.
    VectorLane(u8),
    /// Zero-based literal row/column pair; validity depends on the matrix shape.
    MatrixCell {
        /// Zero-based row, required to be within the literal matrix shape.
        row: u8,
        /// Zero-based column, required to be within the literal matrix shape.
        column: u8,
    },
    /// Component projection (`.re` or `.im`) on a `complex<T>` place.
    ComplexPart(MirComplexPart),
}

/// Which component of a `complex<T>` value a [`MirProjection::ComplexPart`] addresses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MirComplexPart {
    /// Real part (`.re`).
    Real,
    /// Imaginary part (`.im`).
    Imag,
}

impl MirProjection {
    /// Borrow the operand of an [`Self::Index`] or [`Self::ProvenIndex`].
    /// Returns `None` for every non-index projection, including vector lanes and matrix cells.
    #[must_use]
    pub fn index_operand(&self) -> Option<&MirOperand> {
        match self {
            Self::Index(index) | Self::ProvenIndex(index) => Some(index),
            _ => None,
        }
    }

    /// Whether the checker proved this projection's index in range.
    #[must_use]
    pub fn is_proven_index(&self) -> bool {
        matches!(self, Self::ProvenIndex(_))
    }
}

/// Literal values embedded directly in MIR.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MirConstant {
    /// Signed integer literal carried exactly in 64 bits.
    Int(i64),
    /// Unsigned integer literal (`number<u64>` magnitude; never sign-encoded).
    UInt(u64),
    /// Floating literal in the `f64` carrier. Derived equality uses floating comparison,
    /// not bit equality: signed zeros compare equal, and NaNs do not compare equal to themselves.
    Float(f64),
    /// Text literal symbol resolved in the program's interner.
    String(Symbol),
    /// ASCII literal symbol; distinct from a text literal despite sharing interned storage.
    Ascii(Symbol),
    /// Boolean literal.
    Bool(bool),
    /// Absent nullable payload (`nihil`), distinct from a unit result.
    Nil,
    /// Unit (`vacuum`) literal with no payload.
    Unit,
    /// Owned byte sequence; empty is the empty byte literal.
    #[serde(rename = "Octeti")]
    Bytes(Vec<u8>),
    /// Interned regular-expression source and optional interned flags; not a compiled matcher.
    Regex {
        /// Pattern text in the accompanying interner.
        pattern: Symbol,
        /// Interned flags text; `None` means no explicit flags.
        flags: Option<Symbol>,
    },
    /// Reference to a lowered MIR function (closure or top-level callable).
    Function(MirFunctionId),
    /// Compiler-owned shape-derived scalar preserved across AIR→MIR: the
    /// element count of a tensor shape (`axis: None`) or the extent of one
    /// axis, carried symbolically when the shape contains `Param` dims.
    /// Symbolic terms are substituted during generic instantiation/finalization in lowering.
    /// `crate::generic::fold_shape_size_constant` normally folds to `Float`, but folds a bare
    /// bound size parameter without an axis to `Int`. A surviving `ShapeSize` is typed as a
    /// float scalar by validation, not as an integer index.
    ShapeSize {
        /// Shape term in the matching index arena; may still contain generic dimensions.
        shape: IndexId,
        /// `None` requests the element-count product. `Some(i)` requests an axis extent;
        /// folding accepts negative axes relative to the end, but runner evaluation of a
        /// surviving constant requires a non-negative axis.
        axis: Option<i64>,
    },
    /// Exact integer literal of the unbounded `inf` width, stored as
    /// canonical decimal digits (`-` sign for negatives,
    /// no leading zeros, no `+`, no separators). Producers must supply that encoding;
    /// this data constructor does not parse it. Appended so the positional
    /// serde index of every earlier variant is unchanged (an FMIR image reads
    /// back by position). Lowering emits it only for a value outside the
    /// `i64`/`u64` constants (a value that fits those stays `Int`/`UInt`);
    /// parse failure in lowering preserves the original digits for downstream rejection.
    /// Consumers must preserve exactness, subject to their explicit resource limits.
    Magnus(String),
    /// Fixed-point decimal literal of parameterized `decimal[W, S]` (`W != 64 || S != 8`),
    /// carrying the signed `W`-bit two's-complement carrier in `i64`, bit width `bits`,
    /// and scale `scale`. Appended so earlier serde indices are unchanged.
    Decimal {
        /// Signed two's-complement scaled carrier.
        carrier: i64,
        /// Bit width `W` in `2..=64`.
        bits: u8,
        /// Decimal scale `S` in `0..=18`.
        scale: u8,
    },
    /// Canonical exact rational components in signed decimal notation.
    Rational {
        /// Reduced signed numerator.
        numerator: String,
        /// Reduced strictly positive denominator.
        denominator: String,
    },
}

impl MirConstant {
    /// Check the decimal spelling of one rational component without parsing it.
    #[must_use]
    pub fn rational_decimal_is_canonical(text: &str, signed: bool) -> bool {
        let digits = if signed {
            text.strip_prefix('-').unwrap_or(text)
        } else {
            text
        };
        !digits.is_empty()
            && digits.bytes().all(|b| b.is_ascii_digit())
            && !(digits.len() > 1 && digits.starts_with('0'))
            && text != "-0"
    }

    /// Whether decimal components encode a reduced rational with positive denominator.
    #[must_use]
    pub fn rational_is_canonical(numerator: &str, denominator: &str) -> bool {
        fn canonical(text: &str, signed: bool) -> Option<handroll::Magnus> {
            if !MirConstant::rational_decimal_is_canonical(text, signed) {
                return None;
            }
            handroll::Magnus::parse_decimal(text).ok()
        }
        let Some(num) = canonical(numerator, true) else {
            return false;
        };
        let Some(den) = canonical(denominator, false) else {
            return false;
        };
        !den.is_zero() && num.gcd(&den) == handroll::Magnus::one()
    }
}

// This marker does not alter derived floating-point `PartialEq`: NaNs remain
// non-reflexive, and construction here does not exclude them.
impl Eq for MirConstant {}

impl std::hash::Hash for MirConstant {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Int(v) => v.hash(state),
            Self::UInt(v) => v.hash(state),
            // WHY: derived `PartialEq` makes `0.0 == -0.0`, so both zeros
            // must share one hash.
            Self::Float(v) => (if *v == 0.0 { 0 } else { v.to_bits() }).hash(state),
            Self::String(v) | Self::Ascii(v) => v.hash(state),
            Self::Bool(v) => v.hash(state),
            Self::Nil | Self::Unit => {}
            Self::Bytes(v) => v.hash(state),
            Self::Regex { pattern, flags } => {
                pattern.hash(state);
                flags.hash(state);
            }
            Self::Function(v) => v.hash(state),
            Self::ShapeSize { shape, axis } => {
                shape.hash(state);
                axis.hash(state);
            }
            Self::Magnus(v) => v.hash(state),
            Self::Rational {
                numerator,
                denominator,
            } => {
                numerator.hash(state);
                denominator.hash(state);
            }
            Self::Decimal {
                carrier,
                bits,
                scale,
            } => {
                carrier.hash(state);
                bits.hash(state);
                scale.hash(state);
            }
        }
    }
}

/// Unary operation lowered into MIR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirUnOp {
    /// Arithmetic negation under the operand/result numeric type rules.
    Neg,
    /// Boolean negation.
    Not,
    /// Bitwise integer complement; width interpretation follows the numeric type.
    BitNot,
    /// Test whether the operand is the absent nullable value.
    IsNil,
    /// Test whether the operand is present.
    IsNotNil,
    /// Numeric square root, also used by register-vector norms. The runner rejects negative
    /// inputs; the tag alone is not proof that an operand is in the accepted domain.
    Sqrt,
    /// Rectified linear unit: `max(0, x)` under the consumer's numeric carrier rules.
    Relu,
    /// Gaussian error linear unit using the tanh approximation:
    /// `0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))`.
    /// This names the approximation, not an accuracy guarantee against exact GELU.
    Gelu,
    /// Hyperbolic tangent: tanh(x). All finite f32 inputs valid.
    Tanh,
    /// Natural exponentiation: e^x. All finite f32 inputs are valid.
    /// Overflow (result non-finite) is rejected per the domain policy.
    Exp,
    /// Natural logarithm: ln(x). Domain: x > 0.
    /// Negative/zero inputs and non-finite results are rejected per the domain policy.
    Log,
    /// Half-precision round trip: round to binary16 with round-to-nearest-even,
    /// then widen back to the floating carrier, retaining binary16 subnormals.
    /// Rounding can overflow binary16 even when the input is finite.
    F16Round,
}

/// Binary operation lowered into MIR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MirBinOp {
    /// Addition; the semantic types distinguish numeric and other supported additions.
    Add,
    /// Arithmetic subtraction.
    Sub,
    /// Arithmetic multiplication.
    Mul,
    /// Floor division for integers, floating division for floating operands.
    Div,
    /// Remainder corresponding to floor division for integer operands.
    Mod,
    /// Floor division retaining a modular-word operand-origin policy and width.
    DivWord(NumericWidth),
    /// Remainder retaining a modular-word operand-origin policy and width.
    ModWord(NumericWidth),
    /// Equality comparison under the operand type's equality rules.
    Eq,
    /// Negated equality comparison.
    NotEq,
    /// Strict less-than comparison.
    Lt,
    /// Strict greater-than comparison.
    Gt,
    /// Less-than-or-equal comparison.
    LtEq,
    /// Greater-than-or-equal comparison.
    GtEq,
    /// Boolean conjunction of explicit inputs; source short-circuit control flow is lowered separately.
    And,
    /// Boolean disjunction of explicit inputs; this tag does not encode a lazy expression tree.
    Or,
    /// Nullable fallback; complex/lazy source evaluation must already be sequenced in MIR.
    Coalesce,
    /// Bitwise integer intersection.
    BitAnd,
    /// Bitwise integer union.
    BitOr,
    /// Bitwise integer exclusive-or.
    BitXor,
    /// Left shift under the operand type's bit/width rules.
    Shl,
    /// Right shift under the operand type's bit/width rules.
    Shr,
}

impl MirBinOp {
    /// Route width attached to a word-origin integer division or remainder.
    #[must_use]
    pub const fn word_route_width(self) -> Option<NumericWidth> {
        match self {
            Self::DivWord(width) | Self::ModWord(width) => Some(width),
            _ => None,
        }
    }

    /// Ordinary arithmetic tag represented by this operation, if it is a routed word division.
    #[must_use]
    pub const fn without_word_route(self) -> Self {
        match self {
            Self::DivWord(_) => Self::Div,
            Self::ModWord(_) => Self::Mod,
            other => other,
        }
    }
}

/// Callable target reference.
///
/// Direct MIR functions are used for functions already lowered into the same
/// program. Definition IDs let validators and probes bridge back to semantic
/// signatures when the callee is known but not represented by a MIR ID.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MirCallee {
    /// Direct function body in this program, resolved by function ID rather than position.
    Function(MirFunctionId),
    /// Semantic callable, including externals, resolved through definition/signature metadata.
    Definition {
        /// Callable definition resolved through the context's signatures/external identities.
        source: DefId,
        /// Explicit semantic type arguments in declaration order; empty means none are supplied.
        type_args: Vec<MirType>,
    },
    /// Statically known captured closure with its explicit hidden environment.
    Closure(MirClosureCallee),
    /// Indirect callable operand whose semantic function type supplies its signature.
    /// A zero-argument `TryCall` also admits an array-typed stepped-cursor settle; the
    /// cursor runtime then supplies its pending error or a unit result.
    Value(MirOperand),
}

impl MirCallee {
    /// Refer to a semantic callable with no explicit type arguments.
    /// Resolution/signature metadata for `source` must accompany the program.
    #[must_use]
    pub fn definition(source: DefId) -> Self {
        Self::Definition {
            source,
            type_args: Vec::new(),
        }
    }

    /// Refer to a semantic callable with type arguments in parameter declaration order.
    /// An empty vector is equivalent to `definition`; arity and substitution are checked later.
    #[must_use]
    pub fn definition_with_type_args(source: DefId, type_args: Vec<MirType>) -> Self {
        Self::Definition { source, type_args }
    }
}

/// Runtime intrinsic call with explicit arguments and result type.
///
/// These nodes keep compiler-known operations distinct from ordinary function
/// calls so validation and backend probes can apply operation-specific arity and
/// type policy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MirRuntimeCall {
    /// Operation-specific contract used by validation and executor capability checks.
    pub intrinsic: MirIntrinsic,
    /// Explicit inputs in the intrinsic's required order; empty only for zero-argument operations.
    pub args: Vec<MirOperand>,
    /// Declared result type, even for unit-returning calls with no destination.
    pub return_ty: MirType,
}

/// Capture access for a host lane body parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirHostLaneCaptureMode {
    /// A value owned by each invocation.
    Owned,
    /// A shared borrow lasting until the launch completes.
    Ref,
    /// A mutable borrow; the producer must guarantee lane-disjoint access.
    MutRef,
}

impl MirHostLaneCaptureMode {
    /// Parameter access posture required for this capture.
    #[must_use]
    pub fn parameter_mode(self) -> MirParamMode {
        match self {
            Self::Owned => MirParamMode::Owned,
            Self::Ref => MirParamMode::Ref,
            Self::MutRef => MirParamMode::MutRef,
        }
    }

    /// Whether the operand has the storage form required by this capture.
    /// Type compatibility and the validity of a place are checked separately.
    #[must_use]
    pub fn accepts_operand(self, operand: &MirOperand) -> bool {
        match self {
            Self::Owned => true,
            Self::Ref | Self::MutRef => matches!(operand, MirOperand::Place(_)),
        }
    }
}

/// Descriptor for a synchronous host lane launch.
///
/// The runtime call supplies an i64 extent followed by the captures in
/// this order. The body takes an i64 lane index and those captures and returns
/// vacuum. Nonpositive extents execute no lanes. Captures remain live until all
/// invocations complete; `min_parallel_lanes` selects the scheduling threshold.
///
/// Execution is sequential: executors evaluate the extent and every capture once,
/// then invoke the body once per lane over `0..max(extent, 0)` in ascending lane
/// order, stopping at the first body failure. Unprojected `MutRef` captures alias
/// caller storage for the whole launch, so writes are visible across lanes and
/// after it; projected reference captures are refused. `min_parallel_lanes` is
/// inert until parallel scheduling exists; it does not change sequential behavior.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirHostLaneLaunch {
    /// Function invoked once per lane.
    pub body: MirFunctionId,
    /// Access modes in capture argument order.
    pub captures: Vec<MirHostLaneCaptureMode>,
    /// Minimum lane count at which parallel scheduling may be used.
    pub min_parallel_lanes: u64,
}

impl MirHostLaneLaunch {
    /// Check the resolved launch operands, result and body signature.
    ///
    /// `operand_types` must contain the resolved type of every operand, including
    /// the extent. The caller must still validate each operand and resolve the
    /// body, as well as supply the semantic i64 and vacuum types.
    #[must_use]
    pub fn accepts_call_signature(
        &self,
        body: &MirFunction,
        operands: &[MirOperand],
        operand_types: &[MirType],
        return_ty: MirType,
        has_destination: bool,
        lane_ty: MirType,
        vacuum_ty: MirType,
    ) -> bool {
        let Some((_, captures)) = operands.split_first() else {
            return false;
        };
        let Some((extent_ty, capture_types)) = operand_types.split_first() else {
            return false;
        };
        !has_destination
            && return_ty.semantic == vacuum_ty.semantic
            && extent_ty.semantic == lane_ty.semantic
            && self.accepts_body_signature(body, captures, capture_types, lane_ty, vacuum_ty)
    }

    /// Check the resolved body signature and capture types before launching.
    ///
    /// `lane_ty` and `vacuum_ty` are the semantic types for i64 and vacuum in
    /// the program's type table. `capture_types` must be resolved in operand
    /// order. This does not validate the operands themselves or the call result.
    #[must_use]
    pub fn accepts_body_signature(
        &self,
        body: &MirFunction,
        operands: &[MirOperand],
        capture_types: &[MirType],
        lane_ty: MirType,
        vacuum_ty: MirType,
    ) -> bool {
        let Some((lane, captures)) = body.params.split_first() else {
            return false;
        };
        body.id == self.body
            && body.return_ty.semantic == vacuum_ty.semantic
            && lane.ty.semantic == lane_ty.semantic
            && lane.mode == MirParamMode::Owned
            && self.accepts_captures(captures, operands)
            && capture_types.len() == captures.len()
            && captures
                .iter()
                .zip(capture_types)
                .all(|(param, ty)| param.ty.semantic == ty.semantic)
    }

    /// Check capture arity, parameter modes, and operand storage forms in order.
    /// The caller must separately validate operand and parameter types and the lane parameter.
    #[must_use]
    pub fn accepts_captures(&self, params: &[MirParam], operands: &[MirOperand]) -> bool {
        self.captures.len() == params.len()
            && self.captures.len() == operands.len()
            && self
                .captures
                .iter()
                .zip(params)
                .zip(operands)
                .all(|((&mode, param), operand)| {
                    param.mode == mode.parameter_mode() && mode.accepts_operand(operand)
                })
    }
}

/// Runtime extent equality checked at a typed tensor boundary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirShapeRelation {
    /// First extent expression, evaluated against the enclosing runtime call's arguments.
    pub left: MirShapeExpr,
    /// Expression required to equal `left`; the relation is symmetric.
    pub right: MirShapeExpr,
}

/// Runtime witness for a generic dimension inferred at a call boundary. The
/// ordinal labels the callee's generic descriptor; the value stays carried by
/// the explicit call arguments and is never part of an instance key.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirShapeBinding {
    /// Zero-based ordinal in the callee's generic descriptor, not an argument index.
    pub parameter: u32,
    /// Runtime expression supplying that dimension without specializing its instance key.
    pub witness: MirShapeExpr,
}

/// An extent expression evaluated against the explicit operands of an enclosing
/// `TensorShapeCheck` or `TensorShapeSize` call. Argument indexes are independent of
/// source local IDs and work for call, entry, and return boundaries. Runtime extent
/// arithmetic is checked; constructing this enum does not prove its operands are valid.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirShapeExpr {
    /// Fixed non-negative extent independent of runtime operands.
    Literal(u64),
    /// Product of tensor extents for a whole-shape element count. The empty
    /// product is one, matching rank-zero tensors.
    Product(Vec<Self>),
    /// Extent read from one scalar operand in the enclosing runtime call.
    ScalarArgument {
        /// Zero-based index into the enclosing runtime call's explicit operands.
        argument: u32,
    },
    /// Extent of one zero-based tensor axis in an explicit call operand.
    TensorAxis {
        /// Zero-based index of the tensor operand in the enclosing call.
        argument: u32,
        /// Zero-based axis of that tensor.
        axis: u32,
    },
    /// Extent of a tensor reached through named fields of an explicit call operand.
    TensorFieldAxis {
        /// Zero-based index of the record/struct operand in the enclosing call.
        argument: u32,
        /// Field path from that operand to the tensor; empty uses the operand itself.
        fields: Vec<Symbol>,
        /// Zero-based axis of the reached tensor.
        axis: u32,
    },
    /// Extent plus a signed offset; runtime evaluation must reject overflow or a negative result.
    Affine {
        /// Non-negative extent expression before adjustment.
        base: Box<Self>,
        /// Signed adjustment applied with checked extent arithmetic.
        offset: i128,
    },
    /// Exact extent division, not truncation; zero divisors and non-divisible values are invalid.
    Divide {
        /// Extent required to be exactly divisible.
        numerator: Box<Self>,
        /// Nonzero literal divisor; validation rejects zero.
        divisor: u64,
    },
}

/// Equalities checked against explicit runtime values before a tensor boundary
/// is crossed. It has no success value; a mismatch follows the caller's
/// existing recoverable-error route.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirShapeCheck {
    /// Required extent equalities; empty means no equality obligations.
    pub relations: Vec<MirShapeRelation>,
    /// Generic dimensions inferred from runtime witnesses; empty means no such bindings.
    pub size_bindings: Vec<MirShapeBinding>,
}

impl MirShapeCheck {
    /// Whether the checked equalities connect these two runtime witnesses.
    /// Only `relations` are walked; `size_bindings` are not consulted, so a
    /// caller that wants a binding to mediate passes its `witness` as an
    /// endpoint. Equality here is structural and includes the reflexive case even
    /// when `relations` is empty. This is graph reachability, not arithmetic simplification
    /// or proof that a runtime check executed. It allocates a visited list and terminates on
    /// cycles.
    #[must_use]
    pub fn proves_equal(&self, left: &MirShapeExpr, right: &MirShapeExpr) -> bool {
        // Treat recorded equalities as undirected edges. Structural witnesses can be
        // connected transitively without pretending to solve their arithmetic expressions.
        let mut reached = vec![left];
        let mut cursor = 0;
        while cursor < reached.len() {
            let current = reached[cursor];
            if current == right {
                return true;
            }
            for relation in &self.relations {
                let next = if &relation.left == current {
                    Some(&relation.right)
                } else if &relation.right == current {
                    Some(&relation.left)
                } else {
                    None
                };
                if let Some(next) = next
                    && !reached.contains(&next)
                {
                    reached.push(next);
                }
            }
            cursor += 1;
        }
        false
    }
}

/// Compiler-owned edge resolution selected by `tensor.limes<via Policy>()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirBuiltinEdgePolicy {
    /// Clamp an out-of-range coordinate to the nearest valid edge.
    Clamp,
    /// Resolve an out-of-range coordinate by the built-in reflection policy.
    Reflect,
    /// Resolve an out-of-range coordinate by the built-in periodic policy.
    Wrap,
}

/// Resolved edge-policy dispatch carried by a limes runtime call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirEdgePolicy {
    /// Compiler-known coordinate remapping policy.
    Builtin(MirBuiltinEdgePolicy),
    /// Resolved user policy helpers; signatures and types must match the limes contract.
    Custom {
        /// Resolved policy definition identifying the user contract.
        policy_def: DefId,
        /// Same-program coordinate-remapping helper required by the policy.
        remap: MirFunctionId,
        /// Optional value-transform helper; `None` leaves the remapped element unchanged.
        transform: Option<MirFunctionId>,
    },
}

/// Device fault-delivery marker: where a handled block opens, closes
/// and delivers queued kernel errors.
///
/// The markers are unit-returning runtime calls with no destination. The MIR runner
/// uses them to manage queued fault delivery across handled-block boundaries. Their
/// representation alone does not establish queued-delivery support in another executor;
/// capability classification and marker handling remain executor responsibilities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirDeviceBlockOp {
    /// A handled block opens. One argument: the handler's error place, which
    /// receives a delivered error's text. `handler` is the `cape` block a
    /// delivery jumps to in this function. `omnia` selects `fac omnia` (queued) over plain
    /// `fac` (a `⇥` kernel call waits at the call).
    Enter { omnia: bool, handler: MirBlockId },
    /// The innermost open block closes. `error_edge` marks the handler-entry
    /// edge (an error already chosen the handler); otherwise the edge is a
    /// fall-through, `rumpe`, `perge` or `redde` and an omnia block delivers.
    Exit { error_edge: bool },
    /// Take an error a delivery point already surfaced (no device work), or
    /// with `sync` complete the queued launches first (the `dum` back-edge).
    Deliver { sync: bool },
}

/// Execution-local permission for selecting proved device variants of host calls.
/// Zero arguments and unit result; independent of handled/failable blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirEligibilityScopeOp {
    /// Open permission to select proven device variants during this execution scope.
    Enter,
    /// Close the innermost active permission scope.
    Exit,
}

/// Compiler-runtime operations that are not ordinary user calls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MirIntrinsic {
    /// Device fault-delivery marker; see [`MirDeviceBlockOp`].
    DeviceBlock(MirDeviceBlockOp),
    /// Check a boolean with an optional message; a false condition follows the host abort policy.
    Assert,
    /// Render arguments through an interned template and return `text`.
    FormatString {
        /// Interned template text interpreted by the runtime formatter.
        template: Symbol,
    },
    /// `value ¶ "spec"`: render one built-in value as `text`.
    ///
    /// `spec` is the validated spec literal's text; executors parse it with
    /// `radix_types::format_spec`. One argument; returns `text`.
    FormatValue {
        /// Interned, semantically validated format specification, not an expression operand.
        spec: Symbol,
    },
    /// Convert a payload according to explicit type, policy, store, and recovery facts.
    Convert(MirConversion),
    /// Compiler-owned collection operation; the shared operation catalog determines its signature.
    Collection(MirCollectionOp),
    /// Unicode scalar classification; takes one `littera` handle and returns `bivalens`.
    CharClassification(radix_types::CharClassification),
    /// Compiler-owned atomic operation with operation-specific access and type requirements.
    Atomic(MirAtomicOp),
    /// Raise a language failure with a message rather than taking an alternate-exit edge.
    ///
    /// Compiler-generated checks and unhandled failable calls use this intrinsic; a host
    /// prints its shared trap line (`error: <text>`). An explicit `mori` uses [`Self::Abort`].
    Panic,
    /// Dispatch a resolved package or kernel service to the execution host.
    Provider(MirProvider),
    /// Open a stream `ad` conversation (Request frame + opaque handle).
    #[serde(rename = "SermoOpen")]
    ChannelOpen,
    /// Patch Request `data` from the stream opener expression.
    #[serde(rename = "SermoSetOpener")]
    ChannelSetOpener,
    /// Operate on a compiler-owned live sermo directional view.
    #[serde(rename = "Sermo")]
    Channel(MirSermoOp),
    /// Read all of stdin to EOF (`lege` with no line argument).
    ReadAll,
    /// Async suspend (`cede`) or generator yield (`cede` inside `@ cursor`).
    #[serde(rename = "Cede")]
    Suspend,
    /// Read one compiler-owned GPU execution builtin inside a device function.
    GpuBuiltin(MirKernelBuiltin),
    /// Expose a `@ cursor` call as a `list<T>`-typed stream for `itera ex` lowering;
    /// the payload's `stepped` flag distinguishes lazy from materialized consumption.
    CursorStream(MirCursorStream),
    /// Gradient handle runtime operation (create, accumulate, read, zero).
    Gradient(MirGradientOp),
    /// Compiler-owned runtime variant-tag check (`est <type>` / `non est <type>`).
    ///
    /// Runner-dispatched type check on the runtime value's variant tag against
    /// a concrete value-carried target type; never attempts extraction. The
    /// MIR runner implements the tag check; other consumers must establish
    /// their own capability rather than assuming MIR representation implies support.
    TypeCheck(MirTypeCheckOp),
    /// Runtime equality obligations for shape terms at tensor call, function
    /// entry, or return boundaries. A consumer without the same recoverable check must
    /// reject this operation rather than silently omitting shape obligations.
    TensorShapeCheck(MirShapeCheck),
    /// Evaluate one runtime shape extent from explicit runtime operands.
    TensorShapeSize(MirShapeExpr),
    /// Declared `thread` reduction. The runtime call IS the declaration site;
    /// the kernel-plan pass resolves it from the carried facts, never by
    /// pattern recognition over the body.
    ///
    /// Arguments: the source tensor operand; then, for
    /// [`MirFilumForm::Grid`] and [`MirFilumForm::Nested`], one extent
    /// operand per source axis (row-major, the `TensorExtent` temps the lane
    /// lowering assigned); then the `coalesce` identity operand when the
    /// source wrote one.
    ///
    /// [`MirFilumForm::Declared`] is the ungrouped `sum`: the plan
    /// pass resolves it to
    /// `crate::kernel_plan::CollectionKernelPlan::DistributedSum`.
    /// [`MirFilumForm::Grid`] is the whole-grid reduction lane region
    /// declaration: the plan pass resolves it to
    /// `crate::kernel_plan::CollectionKernelPlan::GridReduce`.
    /// [`MirFilumForm::Nested`] is the reduction inside the body of a lane
    /// region; it validates like `Grid` but resolves
    /// to no plan here — later lowering owns it.
    #[serde(rename = "FilumReduce")]
    ThreadReduce(MirFilumReduceOp),
    /// Ordered whole-source prefix operation. The runtime call is the typed
    /// declaration site for both the reference interpreter and device plan.
    /// Its arguments are the source tensor, term captures and helper, then
    /// one capture/helper pair per grouped key axis.
    Scan(MirScanOp),
    /// Deep duplicate-then-own for the `copy` access marker: the lone argument
    /// is the source value; the result is an
    /// independent deep copy of the same payload type — no container, field,
    /// or element storage is shared with the source, which stays live.
    /// Lowered at `copy` bind initialization and `copy` parameter entry.
    Duplicate,
    /// A scalar operator applied per element over tensors. Operands are
    /// tensors or scalars in the operator's own order (one
    /// scalar broadcasts; two tensors have identical shapes); the result is a
    /// tensor typed by `return_ty`, except that whole-tensor equality yields a scalar.
    /// Each lifted element follows the scalar operator and is stored under the result
    /// element type. Both operands of `And`/`Or` and all three of `Select` are evaluated.
    /// The MIR runner supplies reference behavior; consumers without it must reject the op.
    TensorLift(MirLiftOp),
    /// IEEE 754 pow (C99 Annex F) over two float operands, the correctly
    /// rounded core of float `potentia`/`power`. The runner evaluates the
    /// host libm pow; representing the operation does not establish support
    /// in another executor.
    Pow,
    /// Resolve a lazy shifted tensor edge view; the single argument is the
    /// shifted receiver and the payload selects its built-in or user policy.
    #[serde(rename = "TensorLimes")]
    TensorEdgePolicy(MirEdgePolicy),
    /// A vector method deferred past lowering. Templates carry it with
    /// symbolic widths; one expander rewrites it into the unrolled lanes once
    /// the width is a literal. No executor or backend ever sees it: a
    /// `VectorOp` that survives to validation is rejected by name.
    VectorOp(MirVectorOp),
    /// Active-execution permission. Appended to preserve the intrinsic tags
    /// carried by existing canonical device bodies.
    EligibilityScope(MirEligibilityScopeOp),
    /// Explicit `mori`: abort the program with a message (`abort: <text>`) rather than a
    /// language trap.
    Abort,
    /// Scalar complex arithmetic, elementary math, or comparison operation.
    Complex(radix_types::MirComplexOp),
    /// Internal fused whole-shape comparison reduction (`⊏`, `⊑`, `⊐`, `⊒`).
    ///
    /// Arguments are `[left, right]` in source evaluation order; reduces
    /// directly to scalar `bool` without allocating an intermediate boolean
    /// mask buffer. Appended to keep existing FMIR discriminants stable.
    ShapedCompare(MirShapedCompare),
    /// Synchronous host lane launch; operands are the extent followed by captures.
    HostLaneLaunch(MirHostLaneLaunch),
    /// Internal axis-permutation carrier for a resolved tensor rearrangement.
    ///
    /// The payload maps each target axis to the source axis it reads, as a
    /// checked bijection over `0..rank`. Appended to keep existing FMIR
    /// discriminants stable. No producer or executor exists yet: a template may
    /// stage the carrier, both specialization paths carry it through unchanged,
    /// and intrinsic validation rejects any survivor by name.
    TensorPermute(MirTensorPermute),
    /// Internal lazy block-scaled contraction, not an executable collection op.
    /// Arguments retain the AIR order: peer, physical weights, scales, optional
    /// biases. The destination is the contraction result, never a scaled buffer.
    ScaledContraction(Box<radix_types::scaled_contraction::ScaledContraction>),
    /// Internal device-resident routed expert contraction.
    RoutedContraction(Box<radix_types::routed_contraction::RoutedContraction>),
    /// Borrow the initialized UTF-8 byte prefix of one text operand.
    TextBytesView,
    /// Single-word bit manipulation operation over a concrete 1..=64-bit integer or raw bits.
    WordBit(radix_types::WordBitOp),
}

/// Checked target-to-source axis permutation carried by
/// [`MirIntrinsic::TensorPermute`].
///
/// Element `i` names the source axis the call's `i`-th target axis reads, so
/// the map is always a nonempty bijection over `0..rank` and every rank is
/// representable because indices are `u8` (rank `<= 255`). Construction and
/// deserialization enforce the bijection, so an arbitrary `Vec<u8>` cannot
/// produce one. The payload owns no [`MirType`] or local id, which is why both
/// specialization paths carry it through unchanged; it has no executor.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "Vec<u8>", into = "Vec<u8>")]
pub struct MirTensorPermute(Vec<u8>);

/// Why an axis-permutation map was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MirTensorPermuteError {
    /// The map was empty; a permutation needs at least one axis.
    Empty,
    /// The rank (or an axis index) exceeds the `u8` index space.
    TooLarge(usize),
    /// The map is not a bijection: this axis is out of range for the rank or
    /// named more than once.
    NotBijective(usize),
}

impl std::fmt::Display for MirTensorPermuteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "axis permutation map is empty"),
            Self::TooLarge(axis) => {
                write!(
                    f,
                    "axis permutation index {axis} exceeds the u8 index space"
                )
            }
            Self::NotBijective(axis) => write!(
                f,
                "axis permutation index {axis} is out of range or repeated"
            ),
        }
    }
}

impl MirTensorPermute {
    /// Check and build a permutation from target-to-source axis indices.
    ///
    /// The identity map of rank `r` is `from_usizes(&(0..r).collect::<Vec<_>>())`.
    pub fn from_usizes(map: &[usize]) -> Result<Self, MirTensorPermuteError> {
        if map.is_empty() {
            return Err(MirTensorPermuteError::Empty);
        }
        if map.len() > u8::MAX as usize {
            return Err(MirTensorPermuteError::TooLarge(map.len()));
        }
        let mut bytes = Vec::with_capacity(map.len());
        for &axis in map {
            let Ok(byte) = u8::try_from(axis) else {
                return Err(MirTensorPermuteError::TooLarge(axis));
            };
            bytes.push(byte);
        }
        Self::try_from(bytes)
    }

    /// The checked target-to-source map, one entry per target axis.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.0
    }

    /// The permutation rank: the number of mapped axes.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.0.len()
    }
}

impl TryFrom<Vec<u8>> for MirTensorPermute {
    type Error = MirTensorPermuteError;

    fn try_from(map: Vec<u8>) -> Result<Self, Self::Error> {
        if map.is_empty() {
            return Err(MirTensorPermuteError::Empty);
        }
        if map.len() > u8::MAX as usize {
            return Err(MirTensorPermuteError::TooLarge(map.len()));
        }
        let rank = map.len();
        let mut seen = [false; u8::MAX as usize];
        for &axis in &map {
            let axis = axis as usize;
            if axis >= rank || seen[axis] {
                return Err(MirTensorPermuteError::NotBijective(axis));
            }
            seen[axis] = true;
        }
        Ok(Self(map))
    }
}

impl From<MirTensorPermute> for Vec<u8> {
    fn from(permute: MirTensorPermute) -> Self {
        permute.0
    }
}

/// Typed metadata carried by [`MirIntrinsic::ShapedCompare`].
///
/// The two call arguments are always `[left, right]` in source evaluation order.
/// `broadcast` identifies which side(s) are shaped versus a broadcast scalar,
/// `family` distinguishes `tensor`, `vector`, and `matrix`, `element` is the
/// shared numeric element type, and `shape` is the shared shape index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MirShapedCompare {
    /// Ordered element predicate (`<`, `<=`, `>`, `>=`).
    pub op: radix_types::shaped_compare::ShapedCompareOp,
    /// Aggregate family (`tensor`, `vector`, or `matrix`).
    pub family: radix_types::shaped_compare::ShapedFamily,
    /// Operand broadcast mode preserving source operand order.
    pub broadcast: radix_types::shaped_compare::ShapedCompareBroadcast,
    /// Shared numeric element type.
    pub element: MirType,
    /// Shared aggregate shape index in the analysis type table.
    pub shape: radix_types::IndexId,
}

/// The scalar operator a lane-wise [`MirVectorOp`] applies per lane.
///
/// `Div` floors on integers and is IEEE on floats; `TrueDiv` (`÷`) converts
/// integer lanes to the result float first and traps an integer zero divisor;
/// `Max` and `Min` (`⊔`, `⊓`) pick the larger or smaller lane (IEEE
/// `maximum`/`minimum`). Every other operator is the plain [`MirBinOp`] of the
/// same name. The comparisons (`Lt Gt LtEq GtEq`, and `Eq`/`NotEq` for `≅`/`≇`)
/// and `And`/`Or` give a bool lane; both lanes are always evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirLaneOp {
    /// Per-lane addition.
    Add,
    /// Per-lane subtraction.
    Sub,
    /// Per-lane multiplication.
    Mul,
    /// Floor division for integer lanes, IEEE division for floating lanes.
    Div,
    /// Per-lane remainder corresponding to the scalar operator.
    Mod,
    /// Convert integer lanes to the result float before division, preserving the zero-divisor trap.
    TrueDiv,
    /// Larger lane under the scalar maximum rule.
    Max,
    /// Smaller lane under the scalar minimum rule.
    Min,
    /// Per-lane strict less-than comparison.
    Lt,
    /// Per-lane strict greater-than comparison.
    Gt,
    /// Per-lane less-than-or-equal comparison.
    LtEq,
    /// Per-lane greater-than-or-equal comparison.
    GtEq,
    /// Per-lane equality comparison yielding boolean lanes.
    Eq,
    /// Per-lane negated equality comparison yielding boolean lanes.
    NotEq,
    /// Boolean conjunction; both lane inputs are evaluated.
    And,
    /// Boolean disjunction; both lane inputs are evaluated.
    Or,
}

impl MirLaneOp {
    /// Return the equivalent plain binary operator.
    /// `None` denotes `TrueDiv`, `Max`, or `Min`, which need dedicated lowering in
    /// `crate::lane_op`.
    #[must_use]
    pub fn bin_op(self) -> Option<MirBinOp> {
        match self {
            Self::Add => Some(MirBinOp::Add),
            Self::Sub => Some(MirBinOp::Sub),
            Self::Mul => Some(MirBinOp::Mul),
            Self::Div => Some(MirBinOp::Div),
            Self::Mod => Some(MirBinOp::Mod),
            Self::Lt => Some(MirBinOp::Lt),
            Self::Gt => Some(MirBinOp::Gt),
            Self::LtEq => Some(MirBinOp::LtEq),
            Self::GtEq => Some(MirBinOp::GtEq),
            Self::Eq => Some(MirBinOp::Eq),
            Self::NotEq => Some(MirBinOp::NotEq),
            Self::And => Some(MirBinOp::And),
            Self::Or => Some(MirBinOp::Or),
            Self::TrueDiv | Self::Max | Self::Min => None,
        }
    }
}

/// The vector method a [`MirIntrinsic::VectorOp`] defers.
///
/// Arity: `Count`, `Norm`, `Normalized`, `Negate`, `Not`, and `Create` take one
/// operand (the receiver; `Create` uses only its declared shape); `Select` takes
/// three (mask, then, else); everything else takes two (receiver, peer).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirVectorOp {
    /// Lane-wise operator between two vectors of the same width. With
    /// `checked`, each lane is stored under the result element type with the
    /// integer store trap (an exact lane that leaves its range traps).
    Elementwise {
        /// Scalar rule applied to matching lanes of the two operands.
        op: MirLaneOp,
        /// Whether each integer result lane passes through the checked element store.
        checked: bool,
    },
    /// Lane-wise operator against one scalar operand (the peer is a
    /// scalar, not a vector): lane `i` is `lane[i] op scalar`, or
    /// `scalar op lane[i]` when `scalar_first` (`s - v`, `s / v`). Operands
    /// are always `[vector, scalar]`, whichever side the scalar was written.
    /// `checked` as for [`Self::Elementwise`].
    ElementwiseScalar {
        /// Scalar rule applied to a vector lane and the peer scalar.
        op: MirLaneOp,
        /// Reverse scalar/operator order while retaining `[vector, scalar]` operand storage order.
        scalar_first: bool,
        /// Whether each integer result lane passes through the checked element store.
        checked: bool,
    },
    /// Lane-wise negation (`-v`); `checked` as for [`Self::Elementwise`].
    Negate {
        /// Whether integer negation results pass through the checked element store.
        checked: bool,
    },
    /// Lane-wise boolean negation (`non m`) of a bool vector.
    Not,
    /// `mask ✓ then ✗ else` over a bool vector: lane `i` takes the then lane
    /// where the mask lane is true, else the else lane. Operands are
    /// `[mask, then, else]`; then and else are each a vector of the mask's
    /// width or one scalar every lane shares. All three are evaluated.
    Select,
    /// Dot product of same-width vectors, yielding one element-typed scalar.
    Dot,
    /// Cross product of three-lane vectors, yielding a vector.
    Cross,
    /// Euclidean norm `sqrt(dot(v, v))` (`norm`), in the element type.
    Norm,
    /// Lane count (`longitudo`): the element count of the vector, an
    /// integer constant once the width is literal.
    Count,
    /// Normalize by the vector norm; the expander emits a zero vector when the norm is
    /// at or below its `NORMALIZE_EPSILON` threshold, avoiding division by a near-zero norm.
    Normalized,
    /// Create a zero-filled vector using the receiver's declared shape, not its runtime contents.
    #[serde(rename = "Crea")]
    Create,
    /// A cataloged unary scalar math function lifted over the lanes: lane `i`
    /// is `f(lane[i])`. Expansion lowers each lane to its collection
    /// operation (`Absolute` for [`MirMathFunction::Abs`], `ScalarMath`
    /// otherwise) and assembles the result vector.
    Math(MirMathFunction),
    /// Lane-wise `x.ldexp(k)` over a float vector and either a scalar integer
    /// exponent or an equal-width integer vector of exponents.
    Ldexp,
    /// Lane-wise fused multiply-add `a.fma(b, c)` over three equal-width float vectors.
    Fma,
    /// Four-lane byte dot product with independently signed operands, yielding i32.
    IntDot {
        /// Interpret the left operand lanes as signed bytes.
        a_signed: bool,
        /// Interpret the right operand lanes as signed bytes.
        b_signed: bool,
    },
}

impl MirVectorOp {
    /// Number of operands.
    #[must_use]
    pub fn arity(&self) -> usize {
        match self {
            Self::Norm
            | Self::Count
            | Self::Normalized
            | Self::Negate { .. }
            | Self::Not
            | Self::Create
            | Self::Math(_) => 1,
            Self::Elementwise { .. }
            | Self::ElementwiseScalar { .. }
            | Self::Dot
            | Self::IntDot { .. }
            | Self::Cross
            | Self::Ldexp => 2,
            Self::Select | Self::Fma => 3,
        }
    }

    /// Stable lowercase name for dumps and diagnostics.
    #[must_use]
    pub fn name(&self) -> &'static str {
        match self {
            Self::Elementwise { .. } => "elementwise",
            Self::ElementwiseScalar { .. } => "elementwise_scalar",
            Self::Negate { .. } => "negate",
            Self::Not => "not",
            Self::Select => "select",
            Self::Dot => "dot",
            Self::IntDot { .. } => "dot4",
            Self::Cross => "cross",
            Self::Norm => "norm",
            Self::Count => "count",
            Self::Normalized => "normalized",
            Self::Create => "crea",
            Self::Math(_) => "math",
            Self::Ldexp => "ldexp",
            Self::Fma => "fma",
        }
    }

    /// `true` when the result is a vector rather than the element scalar.
    #[must_use]
    pub fn returns_vector(&self) -> bool {
        !matches!(
            self,
            Self::Dot | Self::IntDot { .. } | Self::Norm | Self::Count
        )
    }
}

/// The scalar operator a [`MirIntrinsic::TensorLift`] applies per element.
///
/// Arity: `Neg` and `Not` take one operand, `Select` takes three (mask,
/// then-value, else-value), everything else takes two. `WholeEq` and
/// `WholeNotEq` (`≡`/`≢` over two tensors) are the exception to the lift: they
/// compare the two whole tensors and yield one scalar `bivalens`, not a tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirLiftOp {
    /// Elementwise scalar addition.
    Add,
    /// Elementwise scalar subtraction.
    Sub,
    /// Elementwise scalar multiplication.
    Mul,
    /// Floor division on integers, IEEE on floats (`/`).
    Div,
    /// Floor remainder on integers (`%`).
    Mod,
    /// True division (`÷`): integers convert to the result float first.
    TrueDiv,
    /// Elementwise arithmetic negation.
    Neg,
    /// Elementwise boolean negation.
    Not,
    /// Elementwise equality yielding a boolean tensor.
    Eq,
    /// Elementwise negated equality yielding a boolean tensor.
    NotEq,
    /// Elementwise strict less-than comparison.
    Lt,
    /// Elementwise strict greater-than comparison.
    Gt,
    /// Elementwise less-than-or-equal comparison.
    LtEq,
    /// Elementwise greater-than-or-equal comparison.
    GtEq,
    /// Elementwise boolean conjunction; both input tensors are evaluated.
    And,
    /// Elementwise boolean disjunction; both input tensors are evaluated.
    Or,
    /// `vel`: the fallback where the element is `nihil`.
    Coalesce,
    /// `⊔`: the larger element (IEEE `maximum`).
    Max,
    /// `⊓`: the smaller element.
    Min,
    /// Elementwise selection from `[mask, then, else]`; all three operands are evaluated.
    Select,
    /// `a ≡ b` over two tensors: one verdict. True when both have the same
    /// shape and every element pair is `≡` (NaN is never `≡`); a shape
    /// difference is `false`, not an error.
    WholeEq,
    /// `a ≢ b` over two tensors: `not (a ≡ b)`.
    WholeNotEq,
}

impl MirLiftOp {
    /// Number of operands.
    #[must_use]
    pub fn arity(self) -> usize {
        match self {
            Self::Neg | Self::Not => 1,
            Self::Select => 3,
            Self::Add
            | Self::Sub
            | Self::Mul
            | Self::Div
            | Self::Mod
            | Self::TrueDiv
            | Self::Eq
            | Self::NotEq
            | Self::Lt
            | Self::Gt
            | Self::LtEq
            | Self::GtEq
            | Self::And
            | Self::Or
            | Self::Coalesce
            | Self::Max
            | Self::Min
            | Self::WholeEq
            | Self::WholeNotEq => 2,
        }
    }

    /// `true` when the result is a tensor; `WholeEq`/`WholeNotEq` give one
    /// `bivalens`.
    #[must_use]
    pub fn returns_tensor(self) -> bool {
        !matches!(self, Self::WholeEq | Self::WholeNotEq)
    }

    /// Stable lowercase name for dumps and diagnostics.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Div => "div",
            Self::Mod => "mod",
            Self::TrueDiv => "true_div",
            Self::Neg => "neg",
            Self::Not => "not",
            Self::Eq => "eq",
            Self::NotEq => "not_eq",
            Self::Lt => "lt",
            Self::Gt => "gt",
            Self::LtEq => "lt_eq",
            Self::GtEq => "gt_eq",
            Self::And => "and",
            Self::Or => "or",
            Self::Coalesce => "coalesce",
            Self::Max => "max",
            Self::Min => "min",
            Self::Select => "select",
            Self::WholeEq => "whole_eq",
            Self::WholeNotEq => "whole_not_eq",
        }
    }
}

/// The reduction operator of a [`MirFilumReduceOp`]; mirrors the closed
/// source family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MirReduceOp {
    /// Add term values.
    Sum,
    /// Multiply term values.
    Product,
    /// Select the greatest term value.
    Max,
    /// Select the least term value.
    Min,
    /// Return coordinates of a greatest term value.
    ArgMax,
    /// Return coordinates of a least term value.
    ArgMin,
    /// Conjunction of boolean terms.
    All,
    /// Disjunction of boolean terms.
    Any,
    /// Count true boolean terms, not all source elements unconditionally.
    Count,
}

impl MirReduceOp {
    /// Stable lowercase name (dumps, diagnostics).
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Sum => "sum",
            Self::Product => "product",
            Self::Max => "max",
            Self::Min => "min",
            Self::ArgMax => "argmax",
            Self::ArgMin => "argmin",
            Self::All => "all",
            Self::Any => "any",
            Self::Count => "count",
        }
    }
}

/// How a [`MirFilumReduceOp`] sits in its kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MirFilumForm {
    /// The ungrouped `sum` inside an ordinary kernel body: the
    /// declared distributed sum, frozen lane width, one workgroup per
    /// `lane_width` source elements.
    Declared,
    /// The kernel's lane region: the node is the launch grid. The
    /// function takes the `Lane` builtin; `lane_width` is the workgroup size
    /// and out-of-range lanes contribute the identity.
    Grid,
    /// A reduction inside the body of a lane region: a `thread lane` reduce
    /// nested in an outer `thread lane` loop.
    /// One workgroup per outer coordinate; lanes stride the inner extent in
    /// chunks of `lane_width`. No second reduction stage, launch split, or `Lane`
    /// parameter of its own. Operands are exactly those of
    /// [`MirFilumForm::Grid`] (source, one extent per axis, optional
    /// identity, a function term's captures and function constant).
    Nested,
}

impl MirFilumForm {
    /// Stable lowercase name (dumps, diagnostics).
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Declared => "declared",
            Self::Grid => "grid",
            Self::Nested => "nested",
        }
    }
}

/// Thread reduction facts carried by [`MirIntrinsic::ThreadReduce`]:
/// the operator, lane binder and workgroup lane width,
/// the per-element binders, and the captured term-body MIR the per-lane
/// inliner replays. The axis count is `coordinates.len()`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MirFilumReduceOp {
    /// Concrete source-free domain and predicate helper for a virtual-space fold.
    #[serde(default)]
    pub virtual_domain: Option<MirVirtualReduceDomain>,
    /// Whether this site requires the defined collective schedule.
    pub ordered: bool,
    /// The reduction operator.
    pub op: MirReduceOp,
    /// Declared sum, whole-grid lane region, or nested lane-region reduction.
    pub form: MirFilumForm,
    /// The `thread lane` directive's source spelling for emitter metadata; `None` carries no name.
    pub filum_binder: Option<Symbol>,
    /// The per-element term binder local the term body reads.
    pub term_binder: MirLocalId,
    /// The term binder's source name, or `None` for an implicit/unnamed element binder.
    pub term_binder_name: Option<Symbol>,
    /// The coordinate binder locals (one per source tensor axis).
    pub coordinates: Vec<MirFilumCoordinate>,
    /// Workgroup lane width `W` (a positive power of two; tails fail closed at
    /// admission for the declared form).
    pub lane_width: u32,
    /// The captured term-body MIR: per-element statements that produce the
    /// `redde` term value into `term_result`. Empty for an identity term that simply
    /// reads the binder, or a function term (see [`Self::term_captures`]).
    pub term_body: Vec<MirStatement>,
    /// A grid-form term that is a first-class MIR function:
    /// `Some(n)` when the term segment ends in a `MirConstant::Function`
    /// and the `n` operands before it are the values
    /// the term captures from before the node. The function's parameters are
    /// those `n` captures (in order), then one per coordinate, then the
    /// element binder; it returns the term value. The function carries its
    /// own control flow and helper calls, which a flat statement list cannot.
    /// `coordinates[i].local` and `term_binder` then name the term function's
    /// own parameter locals. `None` is the flat-list form (the declared sum,
    /// and a grid term with no body, whose term is the element binder).
    /// Group-key capture/function segments, when present, follow this segment.
    pub term_captures: Option<u32>,
    /// Flat-body result local; for an identity term it is `term_binder`. The function-term
    /// form also records the binder here, but obtains the value from the helper's return.
    pub term_result: MirLocalId,
    /// The type of the per-element term value.
    pub term_ty: MirType,
    /// Group-key functions and the literal result extents for a grouped sum
    /// or count. Each key has its own typed helper and explicit captures so
    /// device lowering can validate every axis before selecting a bucket. `None` is ungrouped.
    pub group: Option<MirFilumGroupOp>,
}

/// The rectangular bounding domain of a source-free space reduction.
///
/// The predicate helper and its captures follow the term helper operands. The
/// helper takes one row-major coordinate per axis and returns membership.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirVirtualReduceDomain {
    /// Bounding extents in declaration order, before applying membership.
    pub extents: Vec<u64>,
    /// Whether the first call operand is a literal coalesce fallback.
    #[serde(default)]
    pub has_fallback: bool,
    /// Operand count immediately preceding the predicate function constant.
    pub predicate_captures: u32,
    /// Optional validated integer factor plan for device whole-space extremum optimization.
    #[serde(default)]
    pub integer_factor_plan: Option<MirDeviceSpaceFactorPlan>,
}

/// Typed index into [`MirDeviceSpaceFactorPlan::captures`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct MirFactorCaptureId(pub u32);

/// Signed integer carrier width admitted for device factor tables and accumulators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum MirDeviceIntWidth {
    /// 32-bit signed integer carrier.
    I32,
    /// 64-bit signed integer carrier.
    I64,
}

impl MirDeviceIntWidth {
    /// Carrier width in bits (`32` or `64`).
    #[must_use]
    pub const fn bits(self) -> u16 {
        match self {
            Self::I32 => 32,
            Self::I64 => 64,
        }
    }

    /// Carrier size in bytes (`4` or `8`).
    #[must_use]
    pub const fn bytes(self) -> u64 {
        match self {
            Self::I32 => 4,
            Self::I64 => 8,
        }
    }

    /// Minimum signed integer representable in this width.
    #[must_use]
    pub const fn min_value(self) -> i128 {
        match self {
            Self::I32 => i32::MIN as i128,
            Self::I64 => i64::MIN as i128,
        }
    }

    /// Maximum signed integer representable in this width.
    #[must_use]
    pub const fn max_value(self) -> i128 {
        match self {
            Self::I32 => i32::MAX as i128,
            Self::I64 => i64::MAX as i128,
        }
    }

    /// Return `true` when `[lo, hi]` is non-empty and fits within this width.
    #[must_use]
    pub const fn fits_i128(self, lo: i128, hi: i128) -> bool {
        lo <= hi && lo >= self.min_value() && hi <= self.max_value()
    }

    /// Return `true` when `range` is valid and fits within this width.
    #[must_use]
    pub const fn fits_range(self, range: MirDeviceIntRange) -> bool {
        self.fits_i128(range.lo as i128, range.hi as i128)
    }
}

/// Closed signed integer interval `[lo, hi]` (`lo <= hi`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MirDeviceIntRange {
    /// Inclusive lower bound.
    pub lo: i64,
    /// Inclusive upper bound.
    pub hi: i64,
}

impl MirDeviceIntRange {
    /// Construct a closed interval when `lo <= hi`.
    #[must_use]
    pub const fn new(lo: i64, hi: i64) -> Option<Self> {
        if lo <= hi {
            Some(Self { lo, hi })
        } else {
            None
        }
    }

    /// Return `true` when `lo <= hi`.
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.lo <= self.hi
    }
}

/// Extremum operator carried by a device space factor plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MirDeviceSpaceExtremumOp {
    /// Minimum scalar score.
    Min,
    /// Maximum scalar score.
    Max,
    /// Point minimizing the score.
    ArgMin,
    /// Point maximizing the score.
    ArgMax,
}

impl MirDeviceSpaceExtremumOp {
    /// Stable lowercase spelling for dumps.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Min => "min",
            Self::Max => "max",
            Self::ArgMin => "argmin",
            Self::ArgMax => "argmax",
        }
    }

    /// Return `true` when this operator matches `op`.
    #[must_use]
    pub const fn matches_reduce_op(self, op: MirReduceOp) -> bool {
        matches!(
            (self, op),
            (Self::Min, MirReduceOp::Min)
                | (Self::Max, MirReduceOp::Max)
                | (Self::ArgMin, MirReduceOp::ArgMin)
                | (Self::ArgMax, MirReduceOp::ArgMax)
        )
    }
}

/// Deterministic tie-breaking policy required for extremum factor plans.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MirDeviceTieBreak {
    /// Ties preserve the earliest member in declaration ordinal order.
    FirstDeclarationOrdinal,
}

/// Output shape and fallback contract for a device space extremum factor plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MirDeviceOutputBinding {
    /// Scalar `min`/`max` score output.
    ScalarScore {
        /// Signed integer width of the score output.
        output_width: MirDeviceIntWidth,
        /// Whether the enclosing reduction carries a fallback operand.
        has_fallback: bool,
    },
    /// Point or coordinate-tuple `argmin`/`argmax` output.
    ArgPointCoordinates {
        /// Number of coordinate axes.
        rank: u8,
    },
}

/// Concrete axis domain encoded without host pointers or runtime allocations.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MirDeviceAxisDomain {
    /// Arithmetic progression of `len` elements starting at `start` with stride `step`.
    Range {
        /// Starting value.
        start: i64,
        /// Step between consecutive elements.
        step: i64,
        /// Positive element count along this axis.
        len: u64,
    },
    /// Exact ordered discrete integer values along this axis.
    ExplicitValues(Vec<i64>),
}

/// Domain membership contract for a device space factor plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MirDeviceMembership {
    /// Every dense bounding-box point is a member.
    Unconstrained,
    /// Membership is filtered by the reduction's predicate helper.
    PredicateHelper {
        /// Number of capture operands preceding the predicate helper function constant.
        predicate_captures: u32,
    },
}

/// Kind and static shape/width bounds of a captured term operand.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MirDeviceFactorCaptureKind {
    /// Captured integer scalar value.
    Scalar {
        /// Signed integer width fitting the scalar capture.
        width: MirDeviceIntWidth,
    },
    /// Captured read-only integer tensor.
    ReadOnlyTensor {
        /// Static tensor rank.
        rank: u8,
        /// Element integer width.
        elem_width: MirDeviceIntWidth,
        /// Known tensor extents when static.
        shape: Vec<u64>,
    },
}

/// Captured operand descriptor aligned with `ThreadReduce` term-capture operands and parameters.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MirDeviceFactorCapture {
    /// Typed plan-local capture identifier (`0..captures.len()`).
    pub id: MirFactorCaptureId,
    /// Zero-based index inside the `ThreadReduce` term-capture operand segment.
    pub term_capture_index: u32,
    /// Matching capture parameter local in the term helper function.
    pub param_local: MirLocalId,
    /// Scalar or read-only tensor metadata.
    pub kind: MirDeviceFactorCaptureKind,
}

/// Logical cell and aligned byte placement of one factor slice inside device scratch storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MirDeviceFactorSlice {
    /// Logical cell offset within the factor scratch buffer.
    pub offset_cells: u64,
    /// Number of logical cells in this slice.
    pub len_cells: u64,
    /// Aligned byte offset within the factor scratch buffer.
    pub offset_bytes: u64,
    /// Byte length (`len_cells * cell_size_bytes`).
    pub len_bytes: u64,
}

/// Indexing mode used when a row-sum tensor read indexes a space axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MirDeviceRowAxisIndexMode {
    /// Tensor index is the axis coordinate position (`0..extent`).
    CoordinatePosition,
    /// Tensor index is the decoded axis value.
    AxisValue,
}

/// Typed algebraic or row-sum term recipe inside a constant, unary, or pair factor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MirDeviceFactorTerm {
    /// Constant integer term `value`.
    Constant {
        /// Constant contribution.
        value: i64,
    },
    /// Linear term `coeff * x_axis`.
    AxisLinear {
        /// Axis index in declaration order.
        axis: u32,
        /// Signed coefficient.
        coeff: i64,
    },
    /// Quadratic square term `coeff * x_axis^2`.
    AxisSquare {
        /// Axis index in declaration order.
        axis: u32,
        /// Signed coefficient.
        coeff: i64,
    },
    /// Bilinear cross term `coeff * x_left * x_right` (`left_axis < right_axis`).
    AxisPairProduct {
        /// Left axis index (`left_axis < right_axis`).
        left_axis: u32,
        /// Right axis index.
        right_axis: u32,
        /// Signed coefficient.
        coeff: i64,
    },
    /// Scalar capture term `coeff * capture`.
    ScalarCapture {
        /// Plan-local scalar capture ID.
        capture: MirFactorCaptureId,
        /// Signed coefficient.
        coeff: i64,
    },
    /// Axis scaled by scalar capture `coeff * x_axis * capture`.
    AxisByScalarCapture {
        /// Axis index in declaration order.
        axis: u32,
        /// Plan-local scalar capture ID.
        capture: MirFactorCaptureId,
        /// Signed coefficient.
        coeff: i64,
    },
    /// Row-sum tensor contribution referenced via a validated read-only tensor capture.
    RowSumTerm {
        /// Finite row count.
        row_extent: u64,
        /// Plan-local read-only tensor capture ID.
        row_tensor_capture: MirFactorCaptureId,
        /// Tensor dimension indexed by the row variable.
        row_dim: u8,
        /// Optional axis index slot `(tensor_dim, axis_index, mode)`.
        axis_dim: Option<(u8, u32, MirDeviceRowAxisIndexMode)>,
        /// Signed coefficient.
        coeff: i64,
    },
}

/// Constant factor slice and proven bounds.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MirDeviceConstantFactor {
    /// Single-cell slice placement in scratch storage.
    pub slice: MirDeviceFactorSlice,
    /// Constant factor terms.
    pub terms: Vec<MirDeviceFactorTerm>,
    /// Proven signed range of the constant factor.
    pub proven_range: MirDeviceIntRange,
}

/// Unary factor slice for one space axis.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MirDeviceUnaryFactor {
    /// Axis index in declaration order.
    pub axis: u32,
    /// Axis extent matching `ordered_extents[axis]`.
    pub extent: u64,
    /// Slice placement in scratch storage.
    pub slice: MirDeviceFactorSlice,
    /// Unary terms referencing only `axis`.
    pub terms: Vec<MirDeviceFactorTerm>,
    /// Proven signed range across all intermediates and cells of this unary slice.
    pub proven_range: MirDeviceIntRange,
}

/// Canonical pairwise factor slice with `left_axis < right_axis`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MirDevicePairFactor {
    /// Left axis index (`left_axis < right_axis`).
    pub left_axis: u32,
    /// Right axis index.
    pub right_axis: u32,
    /// Extent of `left_axis`.
    pub left_extent: u64,
    /// Extent of `right_axis`.
    pub right_extent: u64,
    /// Slice placement in scratch storage (`left_extent * right_extent` cells).
    pub slice: MirDeviceFactorSlice,
    /// Pair terms referencing only `left_axis` and `right_axis`.
    pub terms: Vec<MirDeviceFactorTerm>,
    /// Proven signed range across all intermediates and cells of this pair slice.
    pub proven_range: MirDeviceIntRange,
}

/// Scratch buffer geometry, alignment, and capacity limits for a device factor plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MirDeviceScratchLimits {
    /// Bytes per factor table cell (`4` or `8`).
    pub cell_size_bytes: u64,
    /// Power-of-two slice alignment in bytes (`>= cell_size_bytes`).
    pub alignment_bytes: u64,
    /// Configured maximum scratch budget in bytes.
    pub max_scratch_bytes: u64,
    /// Maximum addressable scratch byte offset (`<= u32::MAX`).
    pub max_address_bytes: u64,
    /// Total logical factor cells across constant, unary, and pair slices.
    pub logical_cell_count: u64,
    /// Total padded scratch size in bytes.
    pub padded_total_bytes: u64,
}

/// Serializable, target-bounded exact-integer factor plan carried on [`MirVirtualReduceDomain`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirDeviceSpaceFactorPlan {
    /// Extremum operator (`min`, `max`, `argmin`, `argmax`).
    pub op: MirDeviceSpaceExtremumOp,
    /// Tie-breaking rule (`FirstDeclarationOrdinal`).
    pub tie_break: MirDeviceTieBreak,
    /// Output shape and fallback contract.
    pub output_binding: MirDeviceOutputBinding,
    /// Bounding axis extents in exact declaration order.
    pub ordered_extents: Vec<u64>,
    /// Coordinate parameter locals of the term helper in exact declaration order.
    pub coordinate_locals: Vec<MirLocalId>,
    /// Element binder parameter local of the term helper.
    pub term_binder: MirLocalId,
    /// Concrete axis domains in declaration order.
    pub axis_domains: Vec<MirDeviceAxisDomain>,
    /// Domain membership filter contract.
    pub membership: MirDeviceMembership,
    /// Captured operands referenced by factor terms.
    pub captures: Vec<MirDeviceFactorCapture>,
    /// Proven carrier width for factor table cells (`I32` or `I64`).
    pub table_cell_width: MirDeviceIntWidth,
    /// Proven carrier width for summing factor terms (`I32` or `I64`).
    pub accumulator_width: MirDeviceIntWidth,
    /// Target maximum integer accumulator width in bits (`32` or `64`).
    pub device_max_bits: u16,
    /// Proven closed signed range of the final score.
    pub proven_score_range: MirDeviceIntRange,
    /// Proven closed signed hull covering all intermediates and conservative running sums.
    pub proven_intermediate_hull: MirDeviceIntRange,
    /// Constant factor table slice and recipe.
    pub constant: MirDeviceConstantFactor,
    /// Strictly ascending unary factor slices.
    pub unary: Vec<MirDeviceUnaryFactor>,
    /// Strictly ascending canonical pair factor slices (`left_axis < right_axis`).
    pub pairs: Vec<MirDevicePairFactor>,
    /// Scratch storage limits and padded size.
    pub scratch: MirDeviceScratchLimits,
}

/// The literal output shape and per-axis key helpers of a grouped reduction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirFilumGroupOp {
    /// Literal bucket extents, one per key expression.
    pub dimensions: Vec<u64>,
    /// Accumulator/result element type. Grouped sums widen here before any
    /// partial is formed; counts keep their fixed `u32` partial carrier.
    pub result_element_ty: MirType,
    /// One scalar helper for each key axis, in result-axis order.
    pub keys: Vec<MirFilumGroupKey>,
}

/// Typed capture contract for one grouped-reduction key helper.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirFilumGroupKey {
    /// Number of explicit capture operands before this helper's function id.
    pub captures: u32,
    /// Checked integer type returned by the key helper.
    pub key_ty: MirType,
}

/// Whether a scan stores the value before or after incorporating the current
/// source element.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MirScanTotal {
    /// Store the accumulator after incorporating the current term.
    Inclusive,
    /// Store the accumulator before incorporating the current term, starting from the identity.
    Exclusive,
}

/// Typed scan facts carried by [`MirIntrinsic::Scan`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MirScanOp {
    /// Whether this site requires the defined collective schedule.
    pub ordered: bool,
    /// The same closed operation family used by reductions. Arg operations
    /// are rejected before MIR lowering.
    pub op: MirReduceOp,
    /// Inclusive or identity-based exclusive output.
    pub total: MirScanTotal,
    /// Whether traversal visits flattened source indexes from last to first.
    pub reverse: bool,
    /// Source tensor rank.
    pub rank: u8,
    /// Term helper result type.
    pub term_ty: MirType,
    /// Scan accumulator and result element type.
    pub result_element_ty: MirType,
    /// Number of capture operands preceding the term helper function id.
    pub term_captures: u32,
    /// Finite grouped key axes, each with the proven key interval and helper.
    /// `None` means one ungrouped prefix accumulation.
    pub group: Option<MirScanGroupOp>,
}

/// Finite key-domain facts and helpers for a grouped scan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirScanGroupOp {
    /// Nonempty key axes in group-domain order, with one explicit capture/helper segment
    /// per axis. Their Cartesian-product cardinality must fit the runtime `u64` carrier.
    pub axes: Vec<MirScanGroupAxis>,
}

/// One key coordinate in the finite group domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirScanGroupAxis {
    /// Lowest valid key value, inclusive.
    pub min: i128,
    /// Positive number of valid values beginning at `min`; the inclusive maximum
    /// `min + extent - 1` must fit `i128`, as checked by scan validation.
    pub extent: u64,
    /// The helper's integer return type.
    pub key_ty: MirType,
    /// Number of capture operands preceding the key helper function id.
    pub captures: u32,
}

/// One coordinate binder of a thread declaration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MirFilumCoordinate {
    /// The coordinate's local (integer; one per tensor axis).
    pub local: MirLocalId,
    /// Interned coordinate name, or `None` when no source/display name is retained.
    pub name: Option<Symbol>,
}

// Kernel plans require `Eq` for carried declarations. This marker leaves the
// derived `PartialEq` comparison unchanged, including floating-point payloads.
impl Eq for MirFilumReduceOp {}

// Scan contracts contain structurally comparable types and metadata, not
// floating-point runtime values; plans retain them as equality-comparable facts.
impl Eq for MirScanOp {}

impl Eq for MirFilumCoordinate {}

/// Type-check intrinsic payload (`est <type>` / `non est <type>`).
///
/// `positive` distinguishes `est` (the runtime tag matches `ty`) from
/// `non est` (the tag does not match). `ty` is the value-carried concrete
/// target type whose runtime variant the operand must match (semantic type
/// id, resolved like [`MirConversion::target_ty`]); inner type parameters
/// are erased at Value boxing time and are not checked.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MirTypeCheckOp {
    /// `true` for a matching tag test; `false` negates the tag comparison.
    pub positive: bool,
    /// Concrete target type whose outer runtime variant is tested, not recursively extracted.
    pub ty: MirType,
}

/// Gradient handle runtime operations.
///
/// These are lower-level than MIR collection ops — they operate on
/// runtime-owned gradient storage identified by opaque handles, not on
/// MIR-level values. Generated backward code emits these to accumulate
/// per-parameter gradients through the `__faber_rt_v1_gradient_*` ABI.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum MirGradientOp {
    /// Allocate a zero-filled gradient handle from `[shape, rank, kind]` arguments.
    /// The runner uses floating zero storage and does not read the kind operand.
    Create,
    /// Add `[handle, data, shape, rank, scale]` into matching gradient storage.
    /// The runner checks incoming shape/length but does not read the scale operand;
    /// earlier cell updates may survive a later accumulation error.
    Accumulate,
    /// Read `[handle]` as a fresh tensor snapshot; an unknown handle is a runtime error.
    Read,
    /// Reset `[handle]` to floating zero without changing shape; returns unit.
    /// An unknown handle is a runtime error.
    Zero,
}

/// Operations on a compiler-owned live conversation or its directional views.
///
/// Arguments and results are carried by the enclosing `MirRuntimeCall`; the host owns
/// transport and resource effects. Close and resource-ID lookup retain failure state for
/// paired flag/message operations used by the lowering-generated recovery sequence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MirSermoOp {
    /// Derive the outbound directional view of a live conversation.
    #[serde(rename = "ViewMeus")]
    SendView,
    /// Derive the inbound directional view of a live conversation.
    #[serde(rename = "ViewTuus")]
    ReceiveView,
    /// Outbound send marker. The current runner returns unit without sending a frame at
    /// this dispatch site; the tag alone is not evidence of transport delivery.
    Send,
    /// `meus.flush()`: push any pending outbound frames and keep the
    /// conversation open (Finish stays the close).
    Flush,
    /// Finish the outbound conversation, distinct from merely flushing pending frames.
    Finish,
    /// `s.close()`: close the handle; `bivalens` says whether this
    /// call closed it. A failure is kept for [`Self::CloseFailed`] and
    /// [`Self::CloseError`], which lowering reads right after.
    Close,
    /// Whether the shared close/resource error mailbox contains an unconsumed message.
    /// Resource-ID failures also set it; reading this flag does not clear it.
    CloseFailed,
    /// Take the shared close/resource error message as `text`. Empty text can mean
    /// either no message or a stored empty message; inspect the failed flag first.
    /// Taking either error accessor clears the shared mailbox.
    CloseError,
    /// Receive one typed frame from the inbound view.
    Receive {
        /// Resolved definition of the typed inbound frame to construct.
        frame: DefId,
    },
    /// Expose received frames as a cursor using the resolved frame definition.
    Cursor {
        /// Resolved definition of each frame produced by the conversation cursor.
        frame: DefId,
    },
    /// Expose a conversation cursor to a list-typed consumer. The runner clones realized
    /// arrays but keeps cursor carriers lazy rather than draining them eagerly.
    DrainCursor,
    /// Release one lexical storage slot without explicitly closing the
    /// conversation. The runtime drops its handle reference; aliases that
    /// escaped the scope keep the conversation alive. This is emitted by
    /// lexical-scope cleanup for resource-bearing locals.
    ReleaseStorage,
    /// Recover an authenticated native resource ID from a retained channel and expected
    /// resource-kind text. The runner returns `-1` and retains failure state on lookup error;
    /// lowering must inspect `ResourceIdFailed` before using the ID.
    ResourceId,
    /// Test the shared close/resource error mailbox without clearing it; equivalent to
    /// `CloseFailed` in the runner, so close failures are also visible here.
    ResourceIdFailed,
    /// Take the shared close/resource error text, clearing the same mailbox as `CloseError`.
    /// Empty text alone cannot distinguish an absent message from a stored empty one.
    ResourceIdError,
}

impl MirSermoOp {
    /// Return the fixed operation name used by dumps and runtime error reporting.
    /// This is not a locale-dependent source spelling or a capability query.
    #[must_use]
    pub fn spelling(&self) -> &'static str {
        match self {
            Self::ReleaseStorage => "release_storage",
            Self::ResourceId => "resource_id",
            Self::ResourceIdFailed => "resource_id_failed",
            Self::ResourceIdError => "resource_id_error",
            Self::SendView => "view_meus",
            Self::ReceiveView => "view_tuus",
            Self::Send => "send",
            Self::Flush => "flush",
            Self::Finish => "finish",
            Self::Close => "close",
            Self::CloseFailed => "close_failed",
            Self::CloseError => "close_error",
            Self::Receive { .. } => "receive",
            Self::Cursor { .. } => "cursor",
            Self::DrainCursor => "drain_cursor",
        }
    }
}

/// `@ cursor` call: the generator's `cede` yields read as a `list<T>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MirCursorStream {
    /// Generator definition resolved through the same signature/definition metadata as calls.
    pub callee: DefId,
    /// `true` when the only consumer is a stepped `itera ex` walk that
    /// re-reads `length` before each index read, preserving lazy execution.
    /// Only unstepped streams may be materialized — a `stepped` stream stays
    /// lazy, and a backend that cannot suspend the generator must decline by name (for example
    /// `stepped cursor stream`) rather than materialize: an eager lowering
    /// changes what the program prints (generator-side output interleaves
    /// with the loop body) and hangs on an unbounded generator under `break`.
    /// A suspending backend may resume the generator one `cede` per step and
    /// abandon it on `rumpe`.
    #[serde(default)]
    pub stepped: bool,
}

/// Conversion intrinsic payload.
///
/// `params` preserve source hints for runtime conversion policy; `recovery`
/// captures explicit inline recovery behavior as a normal MIR operand, and
/// `recovery_block` is its explicit failure CFG successor when the operand is
/// produced by deferred MIR statements.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MirConversion {
    /// `Some` for an implicit checked store: the slot's policy applies at
    /// runtime and failure traps rather than entering the alternate-exit
    /// channel. The site identifies the slot in the trap message. `None`
    /// means no checked-store site, including proven narrowing conversions.
    #[serde(default)]
    pub store: Option<radix_hir::HirStoreSite>,
    /// Conversion category; determines whether runtime policy or a producer proof applies.
    pub flavor: MirConversionFlavor,
    /// Type of the input payload before conversion.
    pub source_ty: MirType,
    /// Required output type; must agree with the enclosing runtime call's result.
    pub target_ty: MirType,
    /// Interned source policy hints in authored order; empty uses the default conversion policy.
    pub params: Vec<Symbol>,
    /// Explicit fallback operand for conversion failure; `None` supplies no inline recovery.
    pub recovery: Option<MirOperand>,
    /// Entry block for deferred fallback evaluation; this is an exceptional CFG edge from the
    /// containing conversion statement. Pure/eager fallbacks have no block.
    #[serde(default)]
    pub recovery_block: Option<MirBlockId>,
    /// Per-definition field defaults for structured extraction; empty supplies no defaults.
    pub struct_defaults: Vec<MirStructFieldDefaults>,
}

/// Conversion-site defaults for `value ↦ genus` extraction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MirStructFieldDefaults {
    /// Target struct definition whose fields these operands initialize.
    pub def_id: DefId,
    /// Named default operands in lowering order; absent fields have no supplied default.
    pub fields: Vec<MirNamedOperand>,
}

/// Conversion implementation category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MirConversionFlavor {
    /// Statically selected cast between the declared source and target types.
    Cast,
    /// Conversion requiring runtime payload/policy checks and any supplied recovery.
    Runtime,
    /// An implicit narrowing store whose value range was proven to fit at
    /// compile time; never traps, carries no store site.
    Proven,
    /// Shape-preserving element conversion. The types carry the original family
    /// and extents; the policy and recovery describe a scalar conversion per cell.
    Shaped,
}

/// Provider classification for host dispatch routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MirProviderKind {
    /// Resolved package provider operation.
    Package,
    /// Compiler-owned kernel-module service identified by the carried module enum.
    Kernel(crate::kernel_module::KernelModule),
}

/// Provider runtime identity retained from module/name resolution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MirProvider {
    /// Dispatch namespace selected by resolution, not by interpreting the name at runtime.
    pub kind: MirProviderKind,
    /// Resolved module path components in the accompanying interner; empty for a root module.
    pub module: Vec<Symbol>,
    /// Resolved operation name in that interner; the execution host supplies its implementation.
    pub name: Symbol,
}

/// Aggregate construction payload.
///
/// Kind and field shape are intentionally separate so validation can reject
/// mismatches such as map construction with ordered fields or struct
/// construction without named operands.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MirAggregate {
    /// Construction family, checked together with the field payload shape.
    pub kind: MirAggregateKind,
    /// Result type; this node describes construction, not a chosen physical byte layout.
    pub ty: MirType,
    /// Inputs in the family's required ordered, named, or keyed form.
    pub fields: MirAggregateFields,
}

/// Domain kind for a constructed aggregate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MirAggregateKind {
    /// Positional tuple fields in type-element order; spreads are unsupported.
    Tuple,
    /// List/array construction with ordered elements and supported list spreads.
    Array,
    /// Structural record with named fields.
    Record,
    /// Capture aggregate described by the matching closure-environment metadata.
    ClosureEnvironment(MirClosureEnvironmentId),
    /// Fresh shared cell holding one positional item: the storage of a
    /// binding captured by reference and rebound somewhere. Executed at the
    /// binding's declaration, so each declaration execution (e.g. each loop
    /// iteration) gets its own cell. The aggregate type is the content type.
    SharedCell,
    /// Map construction with keyed entries, not positional fields.
    Map,
    /// Set construction from ordered elements.
    Set,
    /// Dense tensor empty-construction marker; nonempty ordered payloads are rejected.
    Tensor,
    /// Sparse tensor empty-construction marker; data operations use separate intrinsic forms.
    SparseTensor,
    /// Interval bounds and optional step in positional order.
    Interval {
        /// Whether the upper bound belongs to the interval.
        inclusive: bool,
    },
    /// Register-vector lanes in lane order; literal width and matching arity are required.
    Vector,
    /// Register-matrix elements in row-major order; literal shape and matching arity are required.
    Matrix,
    /// Nominal struct definition, with fields checked against the context schema.
    Struct(DefId),
    /// Variant-constructor definition, not the parent enum; payload schema comes from the context.
    EnumVariant(DefId),
    /// 4 KiB page-aligned buffer zero-initialization (`p1`–`p32` / `pages[N]`).
    Pages,
    /// Complex value `[re, im]` construction (`complex<T>` / `cf32` / `cf64`).
    Complex,
    /// Typed space point coordinates in authored axis declaration order (`point<S>`).
    Point,
}

/// Field payload shape for aggregate construction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MirAggregateFields {
    /// Positional items in construction order; empty represents zero positional inputs.
    Ordered(Vec<MirAggregateItem>),
    /// Fields paired with interned names; schemas determine required/optional fields.
    Named(Vec<MirNamedOperand>),
    /// Key/value entries in construction order, used by maps.
    Keyed(Vec<MirKeyValueOperand>),
}

/// Ordered aggregate element, either a single operand or a spread.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MirAggregateItem {
    /// One element value, without flattening.
    Operand(MirOperand),
    /// Expand a list operand into ordered construction elements; unsupported for most
    /// aggregate kinds.
    Spread(MirOperand),
}

/// Named aggregate field value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MirNamedOperand {
    /// Field symbol in the same interner as the aggregate schema.
    pub name: Symbol,
    /// Operand providing this field's value.
    pub value: MirOperand,
}

/// Key/value aggregate entry used by map construction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MirKeyValueOperand {
    /// Map key operand; precedes its value in flattened operand traversal.
    pub key: MirOperand,
    /// Operand associated with the key in this entry.
    pub value: MirOperand,
}

/// Explicit nullable-value operation.
///
/// Nullable behavior is represented as MIR operations instead of implicit codegen
/// convention so validation can enforce option payload/result contracts before
/// target-specific lowering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MirOptionOp {
    /// Construct the absent nullable value.
    None,
    /// Construct a present nullable value from its payload.
    Some(MirOperand),
    /// Return whether an optional operand is absent.
    IsNil(MirOperand),
    /// Return whether an optional operand is present.
    IsNotNil(MirOperand),
    /// Extract a payload according to an asserted or producer-proven non-null guarantee.
    Unwrap {
        /// Nullable operand whose payload is requested.
        value: MirOperand,
        /// Whether presence is checked or assumed from analysis.
        mode: MirOptionUnwrapMode,
    },
    /// Read the fallback only when `value` is absent. Any earlier statements computing
    /// the fallback have already run; this node cannot undo their effects.
    Coalesce {
        /// Primary nullable operand tested for absence.
        value: MirOperand,
        /// Alternative operand read only when the primary is absent.
        fallback: MirOperand,
    },
    /// Return absence for an absent base; otherwise apply one optional-chain link.
    Chain {
        /// Nullable operand; absence skips the link.
        base: MirOperand,
        /// Single field, index, or call step on the present branch.
        link: MirOptionChainLink,
    },
}

/// Policy for unwrap operations after semantic nullability analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirOptionUnwrapMode {
    /// Check for absence at runtime; the runner calls the host abort policy on nil.
    Assert,
    /// Trust upstream non-null analysis. Nil is invalid MIR execution and the runner
    /// reports an error.
    Assume,
}

/// One optional-chain step from a nullable base.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MirOptionChainLink {
    /// Read a named field from the present base.
    Field(Symbol),
    /// Read a constructor-qualified payload field from the present base.
    VariantField {
        /// Constructor definition qualifying the payload.
        variant: DefId,
        /// Field symbol in that constructor's payload schema.
        field: Symbol,
    },
    /// Read an indexed element from the present base using optional-index semantics.
    Index(MirOperand),
    /// Invoke an explicit callee when the base is present; arguments are already lowered
    /// and the runner does not implicitly prepend the base to them.
    Call {
        /// Explicit non-failable callable; the optional base is not an implicit argument.
        callee: MirCallee,
        /// Complete explicit argument list in signature order.
        args: Vec<MirOperand>,
    },
}

#[cfg(test)]
#[path = "nodes_test.rs"]
mod nodes_test;

/// Name a definition within the compiler's matching embedded Norma archive.
/// Use the original module-local definition, never a linked program's MIR ID.
/// The generic modules are instantiated by the consuming program.
#[must_use]
pub fn norma_symbol(module: &str, source: u32) -> Option<String> {
    if matches!(
        module,
        "crypto" | "deque" | "order" | "sink" | "sorted_map" | "tensor" | "vector"
    ) || module.is_empty()
    {
        return None;
    }
    use std::fmt::Write as _;
    let mut name = String::from("faber_norma_v1_");
    for byte in module.bytes() {
        write!(name, "{byte:02x}").expect("write into String");
    }
    Some(format!("{name}_{source}"))
}
