//! Checker-local inference state for type-level sizes and tensor shapes.
//!
//! Type lowering supplies index holes in a `TypeTable`; typechecking in
//! `passes/typecheck/index_infer.rs` registers them, adds fresh holes and shape
//! constraints, and consumes resolved or finalized index IDs. This module owns
//! the hole registry and substitution map. `index_unify` owns equality and
//! broadcasting; constraint generation and diagnostic emission stay with callers.
//!
//! All IDs and variables must come from the same live type arena. Substitutions
//! must be acyclic, including any supplied through `rebind`. Solving mutates the
//! map and may allocate index terms; a failed constraint does not roll back
//! bindings already made. Finalization rejects remaining holes and detected
//! arithmetic errors, but accepts symbolic parameters, runtime extents, and the
//! unspecified-shape sentinel. It is not a runtime shape proof: the separate
//! `shape_obligations` carrier retains dynamic checks for MIR lowering.
//!
//! Failures are booleans or `IndexInferError` values, not emitted diagnostics.
//! There is no file access or process execution. Callers choose where to report
//! missing shapes, incompatible constraints, and unsupported tensor conversions.

use super::TypeTable;
use super::index::{IndexExpr, IndexId, IndexVar};
use super::index_unify::{IndexUnifier, IndexUnifyError};
use handroll::FxHashMap;
use radix_types::{IndexArithmeticError, add_index_constant, divide_index_exact};

/// Fallback text for a required tensor shape that inference could not establish.
pub const MISSING_TENSOR_SHAPE_MSG: &str = "cannot infer tensor shape";
/// Fallback text for incompatible type-level dimensions or shapes.
pub const INCOMPATIBLE_INDEX_MSG: &str = "index shapes are incompatible";
/// Fallback text when a tensor shape conversion has no supported rule.
pub const TENSOR_SHAPE_CONVERSION_MSG: &str =
    "tensor shape conversion is not supported for this pair";
/// Fallback text when tensor element types have no supported conversion.
pub const TENSOR_ELEMENT_CONVERSION_MSG: &str =
    "tensor element-type conversion is not supported for this pair";
/// Fallback text refusing to choose an implicit element for tensor-to-scalar conversion.
pub const TENSOR_TO_SCALAR_CONVERSION_MSG: &str = "tensor to scalar conversion has no default element pick; use `accipe(index)` for indexed reads";
/// Fallback text refusing to invent a broadcast shape for scalar-to-tensor conversion.
pub const SCALAR_TO_TENSOR_CONVERSION_MSG: &str = "scalar to tensor conversion has no default broadcast shape; use `crea(shape, fill)` or `structa`";

/// A relation between index terms gathered during typechecking.
///
/// Both operands belong to the checker's type arena. Applying a relation may
/// bind holes; it is not a stored runtime guard or a diagnostic with a span.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexConstraint {
    /// Require strict unification: tuple ranks match and dimensions unify
    /// pairwise, with no size-one stretching.
    Equal(IndexId, IndexId),
    /// Unify tuple shapes by trailing alignment and size-one stretching.
    /// Whole-shape `Unspecified` accepts the other operand under this policy.
    Broadcast(IndexId, IndexId),
}

/// Hole registry and substitutions for one checker and its matching type arena.
///
/// The registry identifies allocated root holes; it is not the solved-term map.
/// `Default` and `new` start both maps empty. Register pre-existing arena holes
/// with `bootstrap_from_types`; reusing this state with another arena is invalid.
/// Registration is bookkeeping, not a prerequisite checked by the unifier: it
/// can bind a valid arena hole even if that variable is absent from the registry.
#[derive(Debug, Clone, Default)]
pub struct IndexInferState {
    /// Original arena node for each registered variable, even after it is solved.
    infer_ids: FxHashMap<IndexVar, IndexId>,
    /// Variable bindings; chains are compressed when resolved by the unifier.
    substitutions: FxHashMap<IndexVar, IndexId>,
}

impl IndexInferState {
    /// Create empty inference state without scanning or allocating in an arena.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register resolve/lowering inference holes already present in `types`.
    ///
    /// Scans the complete index arena, preserving any existing registry entry
    /// and all substitutions. Repeated registration against the same arena is
    /// harmless; this does not reset state for another analysis.
    ///
    /// # Panics
    /// Panics if an index arena position cannot be represented by `u32`.
    pub fn bootstrap_from_types(&mut self, types: &TypeTable) {
        for index in 0..types.index_count() {
            let id = IndexId(u32::try_from(index).expect("index table fits u32"));
            let IndexExpr::Infer(var) = types.get_index(id) else {
                continue;
            };
            self.infer_ids.entry(*var).or_insert(id);
        }
    }

    /// Allocate and register a fresh root hole in this state's type arena.
    /// The returned ID names `IndexExpr::Infer`; no substitution is installed.
    pub fn fresh_hole(&mut self, types: &mut TypeTable) -> IndexId {
        let var = types.fresh_index_infer_var();
        let id = types.intern_index(IndexExpr::Infer(var));
        self.infer_ids.insert(var, id);
        id
    }

    /// Borrow registered variables and their original hole IDs, solved or not.
    /// Holes allocated elsewhere are absent until bootstrapped.
    #[must_use]
    pub fn infer_ids(&self) -> &FxHashMap<IndexVar, IndexId> {
        &self.infer_ids
    }

    /// Borrow current bindings, which may still contain chains or nested holes.
    /// Registry membership alone does not imply a substitution exists.
    #[must_use]
    pub fn substitutions(&self) -> &FxHashMap<IndexVar, IndexId> {
        &self.substitutions
    }

    /// Lend this state's bindings and the matching arena to a fresh unifier.
    /// Its occurs-check cache is local to that borrow; all binding and arena
    /// changes remain visible after the unifier is dropped.
    pub fn unifier<'a>(&'a mut self, types: &'a mut TypeTable) -> IndexUnifier<'a> {
        IndexUnifier::new(types, &mut self.substitutions)
    }

    /// Replace a variable's binding with an authoritative witness, unchecked.
    ///
    /// Typechecking uses this to install formal runtime-axis witnesses at function
    /// entry. Unlike a new equality constraint, replacement does not reconcile any
    /// existing binding. This bypasses unification and the occurs check: the caller
    /// must supply an arena-local, acyclic binding, including no self-reference.
    /// It neither allocates a hole nor adds the variable to the registry.
    pub fn rebind(&mut self, var: IndexVar, id: IndexId) {
        self.substitutions.insert(var, id);
    }

    /// Chase root-hole substitutions and path-compress their chains.
    /// Compound children are not rebuilt; use `canonicalize` for that.
    ///
    /// # Panics
    /// Panics for an out-of-arena traversed ID or an index count exceeding `u32`.
    pub fn resolve(&mut self, types: &mut TypeTable, id: IndexId) -> IndexId {
        self.unifier(types).resolve(id)
    }

    /// Inspect the stored root without following substitutions.
    /// `Some` identifies a hole even if already bound; `None` means the stored
    /// root is not `Infer`, not that its children are fully resolved.
    ///
    /// # Panics
    /// Panics if `id` is outside `types`.
    #[must_use]
    pub fn infer_var_of(&self, types: &TypeTable, id: IndexId) -> Option<IndexVar> {
        match types.get_index(id) {
            IndexExpr::Infer(var) => Some(*var),
            _ => None,
        }
    }

    /// Whether the resolved root is still an inference hole.
    /// Nested holes inside a tuple or arithmetic term do not make this true.
    /// Resolution can compress substitutions.
    ///
    /// # Panics
    /// Has the arena-ID and index-count requirements of `resolve`.
    pub fn is_unresolved_hole(&mut self, types: &mut TypeTable, id: IndexId) -> bool {
        let resolved = self.resolve(types, id);
        self.infer_var_of(types, resolved).is_some()
    }

    /// Whether a hole remains at the root or inside tuple/arithmetic children.
    /// Symbolic parameters, runtime extents, and `Unspecified` are not holes.
    /// Resolution can compress substitutions; it does not emit a diagnostic.
    ///
    /// # Panics
    /// Has the arena-ID and index-count requirements of `resolve` recursively.
    pub fn contains_unresolved_hole(&mut self, types: &mut TypeTable, id: IndexId) -> bool {
        let resolved = self.resolve(types, id);
        match types.get_index(resolved).clone() {
            IndexExpr::Infer(_) => true,
            IndexExpr::Tuple(dims) => dims
                .into_iter()
                .any(|dim| self.contains_unresolved_hole(types, dim)),
            IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
                self.contains_unresolved_hole(types, base)
            }
            IndexExpr::Divide { numerator, .. } => self.contains_unresolved_hole(types, numerator),
            _ => false,
        }
    }

    /// Apply every constraint in input order, returning false if any fails.
    ///
    /// An empty list succeeds. Failure does not stop the remaining constraints,
    /// identify the failed relation, or roll back earlier or partial bindings.
    /// Callers needing a diagnostic must retain the original constraints. The
    /// unified broadcast shape is discarded; success alone does not provide the
    /// resulting shape or a canonicalized copy of either operand.
    ///
    /// # Panics
    /// Has the arena-ID and index-count requirements of the underlying unifier.
    pub fn solve_constraints(
        &mut self,
        types: &mut TypeTable,
        constraints: &[IndexConstraint],
    ) -> bool {
        let mut ok = true;
        for constraint in constraints {
            let mut unifier = self.unifier(types);
            let result = match *constraint {
                IndexConstraint::Equal(a, b) => unifier.unify(a, b),
                IndexConstraint::Broadcast(a, b) => unifier.unify_broadcast(a, b),
            };
            if result.is_err() {
                ok = false;
            }
        }
        ok
    }

    /// Rebuild tuple and arithmetic children with current substitutions.
    ///
    /// Known arithmetic is folded where valid; invalid arithmetic is preserved
    /// structurally for finalization to classify. Remaining holes, symbolic
    /// leaves, and `Unspecified` are allowed. This may allocate arena nodes and
    /// compress substitutions; the returned ID belongs to the same arena.
    ///
    /// # Panics
    /// Has the arena-ID and index-count requirements of `resolve` recursively.
    pub fn canonicalize(&mut self, types: &mut TypeTable, id: IndexId) -> IndexId {
        let resolved = self.resolve(types, id);
        match types.get_index(resolved).clone() {
            IndexExpr::Tuple(dims) => {
                let canonical = dims
                    .iter()
                    .map(|dim| self.canonicalize(types, *dim))
                    .collect();
                types.intern_index(IndexExpr::Tuple(canonical))
            }
            IndexExpr::Affine { base, offset } => {
                let base = self.canonicalize(types, base);
                // Preserve a failed fold rather than losing the expression
                // that finalize needs to classify as invalid arithmetic.
                add_index_constant(types, base, offset)
                    .unwrap_or_else(|_| types.intern_index(IndexExpr::Affine { base, offset }))
            }
            IndexExpr::Divide { numerator, divisor } => {
                let numerator = self.canonicalize(types, numerator);
                divide_index_exact(types, numerator, divisor).unwrap_or_else(|_| {
                    types.intern_index(IndexExpr::Divide { numerator, divisor })
                })
            }
            IndexExpr::Scale { base, factor } => {
                let base = self.canonicalize(types, base);
                radix_types::scale_index(types, base, factor)
                    .unwrap_or_else(|_| types.intern_index(IndexExpr::Scale { base, factor }))
            }
            _ => resolved,
        }
    }

    /// Canonicalize a term and reject detected arithmetic errors or unsolved holes.
    ///
    /// Success returns an arena-local term with no remaining holes; symbolic
    /// parameters and runtime extents need not be concrete. `Unspecified` is
    /// accepted, so callers still own any requirement for an explicit shape.
    /// Allocations and substitution compression are retained even on error.
    /// Only the requested term is finalized: unrelated holes can remain in the
    /// registry or substitution map without making this call fail.
    ///
    /// # Errors
    ///
    /// Returns [`IndexInferError::UnboundHole`] when the index term still
    /// contains an unresolved inference variable after substitution and
    /// canonicalization. Returns `InvalidArithmetic` first if canonicalization
    /// exposes invalid natural-number arithmetic, even when another hole remains.
    /// Arithmetic with still-symbolic leaves may defer range or divisibility
    /// checks; success is not proof that every runtime instantiation is valid.
    ///
    /// # Panics
    /// Has the arena-ID and index-count requirements of `canonicalize`.
    pub fn finalize(
        &mut self,
        types: &mut TypeTable,
        id: IndexId,
    ) -> Result<IndexId, IndexInferError> {
        let canonical = self.canonicalize(types, id);
        if let Some(error) = index_arithmetic_error(canonical, types) {
            return Err(IndexInferError::InvalidArithmetic(error));
        }
        if self.contains_unresolved_hole(types, canonical) {
            Err(IndexInferError::UnboundHole)
        } else {
            Ok(canonical)
        }
    }

    /// Classify a constraint failure for diagnostics.
    ///
    /// Callers invoke this only after [`Self::solve_constraints`] reports failure;
    /// a successful retry maps to [`IndexInferError::Mismatch`] as a conservative
    /// fallback. This retries real unification, not a read-only classification:
    /// it may allocate terms and retain additional bindings or path compression.
    ///
    /// # Panics
    /// Has the arena-ID and index-count requirements of the underlying unifier.
    pub fn constraint_error(
        &mut self,
        types: &mut TypeTable,
        constraint: IndexConstraint,
    ) -> IndexInferError {
        let mut unifier = self.unifier(types);
        let classify = |result: Result<IndexId, IndexUnifyError>| match result {
            Err(IndexUnifyError::Occurs) => IndexInferError::Occurs,
            Err(IndexUnifyError::Mismatch) | Ok(_) => IndexInferError::Mismatch,
        };
        match constraint {
            IndexConstraint::Equal(a, b) => classify(unifier.unify(a, b)),
            IndexConstraint::Broadcast(a, b) => classify(unifier.unify_broadcast(a, b)),
        }
    }
}

/// Find the first tuple/arithmetic failure without requiring symbolic leaves
/// to become concrete. Arithmetic is checked before reporting unresolved holes.
fn index_arithmetic_error(id: IndexId, types: &TypeTable) -> Option<IndexArithmeticError> {
    match types.get_index(id) {
        IndexExpr::Tuple(dims) => dims
            .iter()
            .find_map(|dim| index_arithmetic_error(*dim, types)),
        IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
            radix_types::evaluate_index_dimension(id, types)
                .err()
                .or_else(|| index_arithmetic_error(*base, types))
        }
        IndexExpr::Divide { numerator, .. } => radix_types::evaluate_index_dimension(id, types)
            .err()
            .or_else(|| index_arithmetic_error(*numerator, types)),
        _ => None,
    }
}

/// Failure classification returned to the caller for diagnostic construction.
/// No source span or localized message is attached here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexInferError {
    /// Finalization found an inference variable with no resolved witness.
    UnboundHole,
    /// A constraint is incompatible, or a diagnostic retry no longer fails.
    Mismatch,
    /// Unification refused a binding that would contain its own variable.
    Occurs,
    /// Finalization detected invalid natural-number arithmetic in a compound term.
    InvalidArithmetic(IndexArithmeticError),
}
