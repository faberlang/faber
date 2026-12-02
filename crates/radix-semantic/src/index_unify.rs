//! Structural equality and broadcast unification for type-level index terms.
//!
//! `IndexInferState` in `index_infer` lends this engine a mutable `TypeTable`
//! and a checker-local substitution map. IDs, variables, and parameter symbols
//! must belong to that arena and its interner; the supplied map and term graph
//! must be acyclic. Successful operations return a representative index ID and
//! retain bindings, path compression, and any newly interned terms. Returned
//! representatives need not have substituted children throughout; recursive
//! canonicalization and hole rejection belong to `index_infer`.
//!
//! Strict unification matches tuple ranks and dimensions without stretching.
//! Broadcast unification aligns tuple shapes at the trailing edge, pads missing
//! leading axes with one, and permits size-one axes to stretch. Arithmetic support
//! is limited to matching structured offsets/divisors and the inverse equations
//! implemented below; this is not a general symbolic solver or runtime guard.
//!
//! Mismatches, invalid arithmetic, and occurs-check failures return
//! `IndexUnifyError`. Failure is not transactional: earlier child bindings and
//! allocations remain. This module emits no diagnostics and performs no I/O;
//! typechecking owns constraint provenance and reports the errors.

use super::TypeTable;
use super::index::{IndexExpr, IndexId, IndexVar};
use handroll::FxHashMap;
use radix_types::{add_index_constant, divide_index_exact};

/// Reason an index unification attempt failed, without diagnostic text or a span.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexUnifyError {
    /// Shapes or dimensions are incompatible under the requested policy.
    Mismatch,
    /// Binding would create a cyclic index substitution.
    Occurs,
}

/// Mutably borrowed index arena and substitutions for one checker.
///
/// Supplied IDs must be arena-local and existing substitutions must be acyclic.
/// Operations can allocate index terms and mutate bindings on both success and
/// failure; dropping this value does not undo either effect. The occurs-check
/// cache is private to this borrow, not shared across independent unifiers.
/// Resolution only follows root bindings. Neither unification mode promises
/// algebraic normalization: distinct stored terms with equal concrete values
/// may still mismatch unless one of the supported structural rules applies.
pub struct IndexUnifier<'a> {
    /// Arena for interpreting inputs and interning reconstructed representatives.
    types: &'a mut TypeTable,
    /// Authoritative bindings, lent by the checker and retained after this borrow.
    substitutions: &'a mut FxHashMap<IndexVar, IndexId>,
    /// Memoized occurs checks by variable and resolved node; binding a new
    /// variable invalidates the cache because reachability may have changed.
    occurs_cache: FxHashMap<(IndexVar, IndexId), bool>,
}

impl<'a> IndexUnifier<'a> {
    /// Borrow an arena and existing substitutions without validating them.
    ///
    /// An empty map starts fresh inference. A nonempty map must reference this
    /// arena and contain no cycles; allocation of the occurs cache is local.
    pub fn new(
        types: &'a mut TypeTable,
        substitutions: &'a mut FxHashMap<IndexVar, IndexId>,
    ) -> Self {
        Self {
            types,
            substitutions,
            occurs_cache: FxHashMap::default(),
        }
    }

    /// Borrow current bindings, including any partial work from failed calls.
    /// Values may be chains or compound terms containing other holes, not fully
    /// canonicalized witnesses; use `resolve` to chase a root binding.
    #[must_use]
    pub fn substitutions(&self) -> &FxHashMap<IndexVar, IndexId> {
        self.substitutions
    }

    /// Chase root inference bindings and path-compress the visited chain.
    ///
    /// Non-hole roots and unbound holes return unchanged; compound children are
    /// not traversed. A bounded chase prevents an endless root walk on malformed
    /// cyclic maps, but does not diagnose them or make them valid input for
    /// recursive operations. Callers must still maintain acyclic substitutions.
    ///
    /// # Panics
    ///
    /// The traversal bound saturates at the maximum representable ID when
    /// the arena contains more entries than `u32` can name. A traversed ID
    /// outside the borrowed arena still panics through the arena lookup.
    pub fn resolve(&mut self, id: IndexId) -> IndexId {
        let mut current = id;
        let mut path: Vec<IndexVar> = Vec::new();
        let mut seen = 0u32;
        let limit = u32::try_from(self.types.index_count()).unwrap_or(u32::MAX);
        while let IndexExpr::Infer(var) = self.types.get_index(current) {
            let var = *var;
            let Some(next) = self.substitutions.get(&var).copied() else {
                break;
            };
            if next == current {
                break;
            }
            path.push(var);
            current = next;
            seen += 1;
            if seen > limit {
                break;
            }
        }
        let representative = current;
        if !path.is_empty() {
            for var in path {
                if self.substitutions.get(&var).copied() != Some(representative) {
                    self.substitutions.insert(var, representative);
                }
            }
        }
        representative
    }

    /// Unify two terms strictly and return an arena-local representative.
    ///
    /// Tuple ranks must match; dimensions unify pairwise without stretching.
    /// Parameters compare by symbol and runtime extents by origin identity, not
    /// by a promise that their dynamic values might be equal. `Unspecified`
    /// matches itself or binds a hole, but is not a wildcard in strict matching.
    /// Supported arithmetic equations may bind holes through checked inverses.
    /// Equal IDs are accepted only after checking stored arithmetic validity.
    /// That check does not substitute compound children first; arithmetic made
    /// invalid by a nested binding can be detected later during finalization.
    ///
    /// # Errors
    ///
    /// Returns [`IndexUnifyError::Mismatch`] when shapes or dimensions are
    /// incompatible, or [`IndexUnifyError::Occurs`] when binding would create
    /// a cyclic substitution. Invalid arithmetic is classified as `Mismatch`.
    /// Earlier child bindings and allocations are retained on error.
    ///
    /// # Panics
    /// Has the arena-ID and index-count requirements of `resolve` recursively.
    pub fn unify(&mut self, a: IndexId, b: IndexId) -> Result<IndexId, IndexUnifyError> {
        let a = self.resolve(a);
        let b = self.resolve(b);
        // Identity alone must not admit an invalid arithmetic term: the same
        // malformed node can appear on both sides of a constraint.
        if contains_invalid_arithmetic(a, self.types) || contains_invalid_arithmetic(b, self.types)
        {
            return Err(IndexUnifyError::Mismatch);
        }
        if a == b {
            return Ok(a);
        }

        match (
            self.types.get_index(a).clone(),
            self.types.get_index(b).clone(),
        ) {
            (IndexExpr::Infer(_), IndexExpr::LengthRange { .. }) => Err(IndexUnifyError::Mismatch),
            (IndexExpr::LengthRange { .. }, IndexExpr::Runtime(_))
            | (IndexExpr::LengthRange { .. }, IndexExpr::Unspecified) => Ok(b),
            (IndexExpr::Literal(value), IndexExpr::LengthRange { min, max, .. })
                if value >= min && max.is_none_or(|upper| value <= upper) =>
            {
                Ok(b)
            }
            (
                IndexExpr::LengthRange {
                    min: actual_min,
                    max: actual_max,
                    ..
                },
                IndexExpr::LengthRange {
                    min: expected_min,
                    max: expected_max,
                    ..
                },
            ) if actual_min >= expected_min
                && match (actual_max, expected_max) {
                    (Some(actual), Some(expected)) => actual <= expected,
                    (Some(_) | None, None) => true,
                    (None, Some(_)) => false,
                } =>
            {
                Ok(b)
            }
            (IndexExpr::Infer(var), _) => self.bind(var, b),
            (_, IndexExpr::Infer(var)) => self.bind(var, a),
            (IndexExpr::Unspecified, IndexExpr::Unspecified) => Ok(a),
            (IndexExpr::Literal(la), IndexExpr::Literal(lb)) if la == lb => Ok(a),
            (IndexExpr::Param(pa), IndexExpr::Param(pb)) if pa == pb => Ok(a),
            (IndexExpr::Runtime(ra), IndexExpr::Runtime(rb)) if ra == rb => Ok(a),
            (IndexExpr::Affine { base, offset }, IndexExpr::Runtime(_)) => {
                self.unify_runtime_affine(base, offset, b)
            }
            (IndexExpr::Runtime(_), IndexExpr::Affine { base, offset }) => {
                self.unify_runtime_affine(base, offset, a)
            }
            (
                IndexExpr::Affine {
                    base: a_base,
                    offset: a_offset,
                },
                IndexExpr::Affine {
                    base: b_base,
                    offset: b_offset,
                },
            ) if a_offset == b_offset => {
                let base = self.unify(a_base, b_base)?;
                add_index_constant(self.types, base, a_offset)
                    .map_err(|_| IndexUnifyError::Mismatch)
            }
            (
                IndexExpr::Divide {
                    numerator: a_numerator,
                    divisor: a_divisor,
                },
                IndexExpr::Divide {
                    numerator: b_numerator,
                    divisor: b_divisor,
                },
            ) if a_divisor == b_divisor => {
                let numerator = self.unify(a_numerator, b_numerator)?;
                divide_index_exact(self.types, numerator, a_divisor)
                    .map_err(|_| IndexUnifyError::Mismatch)
            }
            (IndexExpr::Affine { base, offset }, IndexExpr::Literal(value)) => {
                self.unify_affine_inverse(base, offset, value)?;
                Ok(b)
            }
            (IndexExpr::Literal(value), IndexExpr::Affine { base, offset }) => {
                self.unify_affine_inverse(base, offset, value)?;
                Ok(a)
            }
            (IndexExpr::Divide { numerator, divisor }, IndexExpr::Literal(value)) => {
                self.unify_divide_inverse(numerator, divisor, value)?;
                Ok(b)
            }
            (IndexExpr::Literal(value), IndexExpr::Divide { numerator, divisor }) => {
                self.unify_divide_inverse(numerator, divisor, value)?;
                Ok(a)
            }
            (
                IndexExpr::Scale {
                    base: a_base,
                    factor: a_factor,
                },
                IndexExpr::Scale {
                    base: b_base,
                    factor: b_factor,
                },
            ) if a_factor == b_factor => {
                let base = self.unify(a_base, b_base)?;
                radix_types::scale_index(self.types, base, a_factor)
                    .map_err(|_| IndexUnifyError::Mismatch)
            }
            (IndexExpr::Scale { base, factor }, IndexExpr::Literal(value)) => {
                if factor == 0 || value % factor != 0 {
                    return Err(IndexUnifyError::Mismatch);
                }
                let expected = self.types.intern_index(IndexExpr::Literal(value / factor));
                self.unify(base, expected)?;
                Ok(b)
            }
            (IndexExpr::Literal(value), IndexExpr::Scale { base, factor }) => {
                if factor == 0 || value % factor != 0 {
                    return Err(IndexUnifyError::Mismatch);
                }
                let expected = self.types.intern_index(IndexExpr::Literal(value / factor));
                self.unify(base, expected)?;
                Ok(a)
            }
            (IndexExpr::Tuple(a_dims), IndexExpr::Tuple(b_dims)) => {
                if a_dims.len() != b_dims.len() {
                    return Err(IndexUnifyError::Mismatch);
                }
                let mut unified = Vec::with_capacity(a_dims.len());
                for (a_dim, b_dim) in a_dims.iter().zip(b_dims.iter()) {
                    unified.push(self.unify(*a_dim, *b_dim)?);
                }
                Ok(self.types.intern_index(IndexExpr::Tuple(unified)))
            }
            _ => Err(IndexUnifyError::Mismatch),
        }
    }

    /// Unify tuple shapes by trailing alignment and size-one stretching.
    ///
    /// Missing leading axes are literal one; an empty tuple has rank zero.
    /// Returns the resulting shape in the borrowed arena. A whole-shape
    /// `Unspecified` accepts the other term, while root holes bind normally.
    /// Stretching applies inside tuple axes, not to unequal standalone literals
    /// or a tuple/literal pair. Other terms fall back to strict unification.
    /// A stored literal one is the stretching case; arithmetic that merely
    /// evaluates to one is not normalized into that case here.
    ///
    /// # Errors
    ///
    /// Returns [`IndexUnifyError::Mismatch`] when shapes or dimensions are
    /// incompatible under the broadcast rule, or [`IndexUnifyError::Occurs`]
    /// when binding would create a cyclic substitution. Invalid arithmetic is
    /// `Mismatch`; earlier bindings and allocations are not rolled back.
    ///
    /// # Panics
    /// Has the arena-ID and index-count requirements of `resolve` recursively.
    pub fn unify_broadcast(&mut self, a: IndexId, b: IndexId) -> Result<IndexId, IndexUnifyError> {
        let a = self.resolve(a);
        let b = self.resolve(b);
        // Identity alone must not admit an invalid arithmetic term: the same
        // malformed node can appear on both sides of a constraint.
        if contains_invalid_arithmetic(a, self.types) || contains_invalid_arithmetic(b, self.types)
        {
            return Err(IndexUnifyError::Mismatch);
        }
        if a == b {
            return Ok(a);
        }

        match (
            self.types.get_index(a).clone(),
            self.types.get_index(b).clone(),
        ) {
            (IndexExpr::Infer(var), _) => self.bind(var, b),
            (_, IndexExpr::Infer(var)) => self.bind(var, a),
            (IndexExpr::Unspecified, IndexExpr::Unspecified) => Ok(a),
            (IndexExpr::Unspecified, _) => Ok(b),
            (_, IndexExpr::Unspecified) => Ok(a),
            (IndexExpr::Tuple(a_dims), IndexExpr::Tuple(b_dims)) => {
                let rank = a_dims.len().max(b_dims.len());
                let mut unified = Vec::with_capacity(rank);
                for pos in 0..rank {
                    let a_dim = self.padded_dim(&a_dims, rank, pos);
                    let b_dim = self.padded_dim(&b_dims, rank, pos);
                    unified.push(self.unify_dim_broadcast(a_dim, b_dim)?);
                }
                Ok(self.types.intern_index(IndexExpr::Tuple(unified)))
            }
            (IndexExpr::Literal(la), IndexExpr::Literal(lb)) if la == lb => Ok(a),
            (IndexExpr::Tuple(_) | IndexExpr::Literal(_), IndexExpr::Literal(_))
            | (IndexExpr::Literal(_), IndexExpr::Tuple(_)) => Err(IndexUnifyError::Mismatch),
            (IndexExpr::Param(pa), IndexExpr::Param(pb)) if pa == pb => Ok(a),
            (IndexExpr::Runtime(ra), IndexExpr::Runtime(rb)) if ra == rb => Ok(a),
            _ => self.unify(a, b),
        }
    }

    /// Address a trailing-aligned axis, synthesizing leading ones as needed.
    /// Internal callers provide `pos < rank` and `rank >= dims.len()`.
    fn padded_dim(&mut self, dims: &[IndexId], rank: usize, pos: usize) -> IndexId {
        let pad = rank - dims.len();
        if pos < pad {
            self.literal_one()
        } else {
            dims[pos - pad]
        }
    }

    /// Axis-level stretching prefers binding a hole over discarding it beside
    /// a one; equal symbolic or runtime terms otherwise use strict matching.
    /// The enclosing shape call has already rejected invalid stored arithmetic.
    fn unify_dim_broadcast(&mut self, a: IndexId, b: IndexId) -> Result<IndexId, IndexUnifyError> {
        let a = self.resolve(a);
        let b = self.resolve(b);
        if a == b {
            return Ok(a);
        }

        match (
            self.types.get_index(a).clone(),
            self.types.get_index(b).clone(),
        ) {
            (IndexExpr::Infer(var), _) => self.bind(var, b),
            (_, IndexExpr::Infer(var)) => self.bind(var, a),
            (IndexExpr::Literal(1), _) => Ok(b),
            (_, IndexExpr::Literal(1)) => Ok(a),
            (IndexExpr::Literal(la), IndexExpr::Literal(lb)) if la == lb => Ok(a),
            (IndexExpr::Param(pa), IndexExpr::Param(pb)) if pa == pb => Ok(a),
            _ => self.unify(a, b),
        }
    }

    /// Allocate the neutral extent used to pad absent leading axes.
    fn literal_one(&mut self) -> IndexId {
        self.types.intern_index(IndexExpr::Literal(1))
    }

    /// Reconcile an existing binding rather than overwriting it. A new binding
    /// must pass the recursive occurs check before it can invalidate the cache.
    fn bind(&mut self, var: IndexVar, target: IndexId) -> Result<IndexId, IndexUnifyError> {
        let target = self.resolve(target);
        if let Some(existing) = self.substitutions.get(&var).copied() {
            let existing = self.resolve(existing);
            return self.unify(existing, target);
        }
        if self.occurs_in(var, target) {
            return Err(IndexUnifyError::Occurs);
        }
        // Compression changes only paths, not reachability, so cached occurs
        // results survive resolve(). A new binding can change reachability.
        self.occurs_cache.clear();
        self.substitutions.insert(var, target);
        Ok(target)
    }

    /// Solve `base + offset = runtime` only when `base` is an inference hole.
    /// The inverse remains a structured runtime affine term so a later shape
    /// boundary can check its natural-number bound. No dynamic range check is
    /// performed here; a non-hole stored base is refused rather than assuming
    /// that two unrelated runtime extents satisfy the equation.
    fn unify_runtime_affine(
        &mut self,
        base: IndexId,
        offset: i128,
        runtime: IndexId,
    ) -> Result<IndexId, IndexUnifyError> {
        if !matches!(self.types.get_index(base), IndexExpr::Infer(_)) {
            return Err(IndexUnifyError::Mismatch);
        }
        let inverse = offset.checked_neg().ok_or(IndexUnifyError::Mismatch)?;
        let target = radix_types::compose_index_affine_constant(self.types, runtime, inverse)
            .map_err(|_| IndexUnifyError::Mismatch)?;
        self.unify(base, target)?;
        Ok(runtime)
    }

    /// Solve `base + offset = value` for `base`, rejecting a negative or
    /// non-representable natural base.
    fn unify_affine_inverse(
        &mut self,
        base: IndexId,
        offset: i128,
        value: u64,
    ) -> Result<(), IndexUnifyError> {
        let base_value = i128::from(value)
            .checked_sub(offset)
            .ok_or(IndexUnifyError::Mismatch)?;
        if base_value < 0 {
            return Err(IndexUnifyError::Mismatch);
        }
        let base_value = u64::try_from(base_value).map_err(|_| IndexUnifyError::Mismatch)?;
        let expected = self.types.intern_index(IndexExpr::Literal(base_value));
        self.unify(base, expected)?;
        Ok(())
    }

    /// Solve `numerator / divisor = value` for `numerator`, requiring a nonzero
    /// divisor and a product representable in `u64`. Exact division makes this
    /// inverse unique; truncating division would not justify the same binding.
    fn unify_divide_inverse(
        &mut self,
        numerator: IndexId,
        divisor: u64,
        value: u64,
    ) -> Result<(), IndexUnifyError> {
        if divisor == 0 {
            return Err(IndexUnifyError::Mismatch);
        }
        let expected_value = value
            .checked_mul(divisor)
            .ok_or(IndexUnifyError::Mismatch)?;
        let expected = self.types.intern_index(IndexExpr::Literal(expected_value));
        self.unify(numerator, expected)?;
        Ok(())
    }

    /// Check whether binding `var` to this term would make it contain itself.
    /// Cache by resolved node; the tuple arm clones dimensions to release the
    /// arena borrow before recursively following substitutions.
    fn occurs_in(&mut self, var: IndexVar, id: IndexId) -> bool {
        let id = self.resolve(id);
        if let Some(&cached) = self.occurs_cache.get(&(var, id)) {
            return cached;
        }
        let result = match self.types.get_index(id) {
            IndexExpr::Infer(found) => *found == var,
            IndexExpr::Tuple(dims) => {
                let dims = dims.clone();
                dims.into_iter().any(|dim| self.occurs_in(var, dim))
            }
            IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
                self.occurs_in(var, *base)
            }
            IndexExpr::Divide { numerator, .. } => self.occurs_in(var, *numerator),
            _ => false,
        };
        self.occurs_cache.insert((var, id), result);
        result
    }
}

/// Reject stored arithmetic failures even when both operands have equal IDs.
/// Symbolic leaves are allowed; this does not first canonicalize substitutions
/// inside compound terms. Finalization in `index_infer` performs that later check.
fn contains_invalid_arithmetic(id: IndexId, types: &TypeTable) -> bool {
    match types.get_index(id) {
        IndexExpr::Tuple(dims) => dims
            .iter()
            .any(|dim| contains_invalid_arithmetic(*dim, types)),
        IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
            radix_types::evaluate_index_dimension(id, types).is_err()
                || contains_invalid_arithmetic(*base, types)
        }
        IndexExpr::Divide { numerator, .. } => {
            radix_types::evaluate_index_dimension(id, types).is_err()
                || contains_invalid_arithmetic(*numerator, types)
        }
        _ => false,
    }
}
