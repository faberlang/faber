//! Typechecker integration for index inference and retained shape obligations.
//!
//! The core `crate::index_infer` and `crate::index_unify` modules own index
//! substitutions and strict/broadcast solving. This module connects those engines
//! to HIR call, function-entry, return, and store boundaries. Known contradictions
//! become diagnostics; equality of dynamic dimensions can instead become rows in
//! `ShapeObligationTable` for MIR lowering. No runtime check is executed here.
//!
//! Inputs are types/indices in this checker's `TypeTable`, binding and nominal-field
//! metadata from collection, and the active boundary context installed by `call.rs`,
//! `item.rs`, expression checking, or stores. IDs, symbols, and field paths must all
//! belong to that analysis. Call rows need `current_shape_call`; entry/return rows
//! need `current_function_def`; store rows need `current_store_expr`. Recording with
//! no owning key is a no-op. Call-argument context takes precedence over return,
//! then store context when choosing runtime axis sources.
//!
//! Solving mutates substitutions and may allocate arena terms, even on failure;
//! there is no transactional rollback. Shape rank is never guessed from a root
//! hole: callers must fall back to ordinary unification where indicated. Dynamic
//! sources retain HIR/binding identities separately from generic instance keys.
//! `generic.rs` uses the size witnesses; `shape_obligations.rs` defines their
//! carrier, consumed by `radix-mir-lower`. A retained relation is a check still to
//! perform, not proof that two extents agree. Successful inference need not make
//! dimensions static, and an empty obligation table is not a general shape proof.
//!
//! The index graph and substitutions must be acyclic; recursive canonicalization
//! and hole queries do not repair cycles. This module appends semantic diagnostics
//! but does no file I/O or process execution. Invalid arena IDs can panic; resolving
//! also assumes the index arena count fits `u32`, as required by the core unifier.

use crate::index::IndexExpr;
use crate::index::IndexId;
use crate::{IndexConstraint, SemanticErrorKind};
use radix_lexer::Span;

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;

struct CollectedTensorShape {
    parameter: u32,
    fields: Vec<Symbol>,
    shape: IndexId,
    span: Span,
    element: bool,
    optional: bool,
}

impl TypeChecker<'_> {
    /// Recognize a whole-shape value binding rather than a scalar extent.
    ///
    /// Unwraps one singleton tuple and accepts a `Runtime(ScalarBinding)` only
    /// when its live binding has an integer-index-vector type after type
    /// inference resolution. Missing bindings and other index forms return
    /// `false`. Does not chase index substitutions; callers pass a resolved
    /// term. The distinction prevents treating a whole shape as a scalar read.
    pub(crate) fn extent_binding_is_value_shape(&self, index: IndexId) -> bool {
        let index = match self.types.get_index(index) {
            IndexExpr::Tuple(dims) => match dims.as_slice() {
                [only] => *only,
                _ => index,
            },
            _ => index,
        };
        let IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(def_id)) =
            self.types.get_index(index)
        else {
            return false;
        };
        self.lookup_binding(*def_id).is_some_and(|binding| {
            crate::numeric_width::is_integer_index_vector(
                self.types,
                self.resolve_inferred_type(binding.ty),
            )
        })
    }

    /// Retain an equality under the owner selected by `boundary`.
    ///
    /// Both indices and `span` belong to this analysis. Call boundaries use
    /// `current_shape_call`, entry/return use `current_function_def`, and stores
    /// use `current_store_expr`. A missing owner silently drops the relation.
    /// Call rows are deduplicated by boundary and resolved left/right terms,
    /// ignoring span; the first row (and its span) is retained. Other rows use
    /// exact equality, including span. Resolved-term comparison handles distinct
    /// IDs allocated for the same index expression. No equality solving or
    /// diagnostic is performed here. Rows retain insertion order within their
    /// owner's vector.
    ///
    /// A call row that reads a call argument's first list element is dropped:
    /// an empty list has no element to read, and a boundary equation cannot
    /// decline at run time. The list's element extents belong to its append
    /// stores, and the function-entry boundary records no element equation
    /// either; a generic size still reaches the callee through another carrier
    /// or through the callee's own first-element witness.
    pub(crate) fn record_shape_relation(
        &mut self,
        left: IndexId,
        right: IndexId,
        span: Span,
        boundary: ShapeRelationBoundary,
    ) {
        let relation = ShapeRelation {
            left,
            right,
            span,
            boundary,
        };
        if boundary == ShapeRelationBoundary::Call {
            let Some(site) = self.shape_site.call else {
                return;
            };
            let existing = self
                .shape_obligations
                .calls
                .get(&site)
                .cloned()
                .unwrap_or_default();
            let left = self.canonicalize_index(left);
            let right = self.canonicalize_index(right);
            if self.index_reads_call_argument_element(left)
                || self.index_reads_call_argument_element(right)
            {
                return;
            }
            let duplicate = existing.iter().any(|row| {
                if row.boundary != ShapeRelationBoundary::Call {
                    return false;
                }
                let existing_left = self.canonicalize_index(row.left);
                let existing_right = self.canonicalize_index(row.right);
                self.types.index_equals(left, existing_left)
                    && self.types.index_equals(right, existing_right)
            });
            if !duplicate {
                self.shape_obligations
                    .calls
                    .entry(site)
                    .or_default()
                    .push(relation);
            }
            return;
        }

        let rows = match boundary {
            ShapeRelationBoundary::Call => return,
            ShapeRelationBoundary::FunctionEntry | ShapeRelationBoundary::FunctionReturn => self
                .fn_scope
                .def_id
                .map(|def_id| self.shape_obligations.functions.entry(def_id).or_default()),
            ShapeRelationBoundary::Store => self
                .store_state
                .current_expr
                .map(|expr| self.shape_obligations.stores.entry(expr).or_default()),
        };
        let Some(rows) = rows else {
            return;
        };
        if !rows.contains(&relation) {
            rows.push(relation);
        }
    }

    /// Allocate a runtime-axis term for the active call, return, or store.
    ///
    /// `axis` is zero-based. Call arguments win over returns, which win over
    /// stores; `None` means none is active. Argument/return terms include
    /// `current_shape_fields`; store terms refer to the initializer expression
    /// without a field path. Does not verify rank or record an obligation.
    /// Call terms use value-argument ordinals so lowering can query an already
    /// evaluated carrier instead of evaluating the argument again.
    pub(crate) fn runtime_boundary_axis(
        &mut self,
        axis: u32,
    ) -> Option<(IndexId, ShapeRelationBoundary)> {
        let source = if let Some(argument) = self.shape_site.argument {
            let source = if self.shape_site.element {
                if !self.shape_site.fields.is_empty() {
                    return None;
                }
                RuntimeExtentId::CallArgumentElementAxis { argument, axis }
            } else if self.shape_site.fields.is_empty() {
                RuntimeExtentId::CallArgumentAxis { argument, axis }
            } else {
                RuntimeExtentId::CallArgumentFieldAxis {
                    argument,
                    fields: self.shape_site.fields.clone(),
                    axis,
                }
            };
            Some((source, ShapeRelationBoundary::Call))
        } else if self.shape_site.element {
            // Return and store boundaries have no first-element carrier for a list value.
            return None;
        } else if let Some(expression) = self.shape_site.return_expr {
            let source = if self.shape_site.fields.is_empty() {
                RuntimeExtentId::ExpressionAxis {
                    expression: expression.0,
                    axis,
                }
            } else {
                RuntimeExtentId::ExpressionFieldAxis {
                    expression: expression.0,
                    fields: self.shape_site.fields.clone(),
                    axis,
                }
            };
            Some((source, ShapeRelationBoundary::FunctionReturn))
        } else if let Some(expression) = self.store_state.current_expr {
            let source = RuntimeExtentId::ExpressionAxis {
                expression: expression.0,
                axis,
            };
            Some((source, ShapeRelationBoundary::Store))
        } else {
            None
        }?;
        Some((
            self.types.intern_index(IndexExpr::Runtime(source.0)),
            source.1,
        ))
    }

    /// Allocate an extent read from an expression-produced tensor carrier.
    ///
    /// View intrinsics use this when result axes come from their receiver.
    /// `expression` is a HIR identity in this analysis, `fields` is an ordered
    /// field-projection path (empty for the expression itself), and `axis` is
    /// zero-based. Does not validate the expression's type/rank, evaluate it,
    /// or add a relation; lowering must preserve the expression as the source.
    pub(crate) fn runtime_expression_axis(
        &mut self,
        expression: HirId,
        fields: &[Symbol],
        axis: u32,
    ) -> IndexId {
        let source = if fields.is_empty() {
            RuntimeExtentId::ExpressionAxis {
                expression: expression.0,
                axis,
            }
        } else {
            RuntimeExtentId::ExpressionFieldAxis {
                expression: expression.0,
                fields: fields.to_vec(),
                axis,
            }
        };
        self.types.intern_index(IndexExpr::Runtime(source))
    }

    /// Unify tensor shapes using the active call, return, or store boundary.
    ///
    /// Both IDs must be in this checker's index arena. `None` requests the
    /// ordinary strict path: no boundary is active, a whole-shape hole needs
    /// ordinary binding, or the terms cannot be split into dimensions here.
    /// `Some(Ok(id))` gives the unified shape, potentially supported by retained
    /// runtime equalities rather than static equality. The actual shape's
    /// tuple/scalar representation is preserved.
    ///
    /// # Errors
    ///
    /// `Some(Err(()))` means a diagnostic was emitted: unknown/unspecified rank
    /// requires an annotation, while rank, arithmetic, or concrete extent
    /// contradictions are incompatible indices. Failure or fallback may follow
    /// partial substitution/obligation changes; neither rolls them back.
    /// Boundary owner keys must be installed to retain runtime relations.
    pub(crate) fn unify_shape_at_boundary(
        &mut self,
        actual_shape: IndexId,
        expected_shape: IndexId,
        span: Span,
    ) -> Option<Result<IndexId, ()>> {
        let boundary = match self.shape_site.active_boundary() {
            ShapeBoundaryKind::Argument(_) => ShapeRelationBoundary::Call,
            ShapeBoundaryKind::ReturnExpr(_) => ShapeRelationBoundary::FunctionReturn,
            ShapeBoundaryKind::None if self.store_state.current_expr.is_some() => {
                ShapeRelationBoundary::Store
            }
            ShapeBoundaryKind::None => return None,
        };
        let actual_shape = self.resolve_index(actual_shape);
        let expected_shape = self.resolve_index(expected_shape);
        // A whole-shape generic parameter (`size Shape` in `tensor<T, Shape>`)
        // is a fresh root hole at the call site: it has no rank to preserve
        // and nothing to relate at runtime, so the ordinary unifier binds it
        // to the actual shape.
        if matches!(self.types.get_index(expected_shape), IndexExpr::Infer(_)) {
            return None;
        }
        // An actual root hole (an intrinsic result such as
        // `seed.from_flat(...)`) is bound by the ordinary unifier to a
        // whole-shape expectation, which carries no rank either. A tuple
        // expectation explicitly supplies axes; against it the hole would
        // require inventing a rank, so that case is diagnosed below along
        // with unspecified shapes. Non-tuple expectations fall back here.
        let actual_is_hole = matches!(self.types.get_index(actual_shape), IndexExpr::Infer(_));
        if actual_is_hole && !matches!(self.types.get_index(expected_shape), IndexExpr::Tuple(_)) {
            return None;
        }
        if actual_is_hole
            || matches!(self.types.get_index(actual_shape), IndexExpr::Unspecified)
            || matches!(self.types.get_index(expected_shape), IndexExpr::Unspecified)
        {
            // A tuple with per-axis Infer terms remains admissible below
            // because its rank is known.
            self.missing_type_annotation(
                radix_diagnostics::DiagnosticId::CannotInferTensorShape,
                span,
            );
            return Some(Err(()));
        }

        let actual_dims = Self::shape_dimensions(actual_shape, self.types)?;
        let expected_dims = Self::shape_dimensions(expected_shape, self.types)?;
        if actual_dims.len() != expected_dims.len() {
            self.incompatible_tensor_index(span);
            return Some(Err(()));
        }

        let unified_dims =
            match self.unify_shape_dimensions(boundary, span, actual_dims, expected_dims) {
                Some(Ok(dims)) => dims,
                Some(Err(())) => return Some(Err(())),
                None => return None,
            };
        let unified = if matches!(self.types.get_index(actual_shape), IndexExpr::Tuple(_)) {
            self.types.intern_index(IndexExpr::Tuple(unified_dims))
        } else {
            unified_dims.first().copied().unwrap_or(actual_shape)
        };
        Some(Ok(unified))
    }

    /// Report a concrete tensor-shape contradiction at `span`.
    fn incompatible_tensor_index(&mut self, span: Span) {
        self.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::IncompatibleTensorIndex,
            span,
        );
    }

    /// Unify equally ranked boundary shapes without discarding runtime evidence.
    ///
    /// The caller checks equal vector lengths; `zip` would otherwise truncate.
    /// An axis must fit `u32`. Rigid equal dimensions remain symbolic; dynamic
    /// actuals are rebased to the carrier and unresolved equalities are retained.
    /// `None` means an axis source was unavailable; `Some(Err(()))` diagnoses a
    /// contradiction. All outcomes retain any earlier mutations.
    fn unify_shape_dimensions(
        &mut self,
        boundary: ShapeRelationBoundary,
        span: Span,
        actual_dims: Vec<IndexId>,
        expected_dims: Vec<IndexId>,
    ) -> Option<Result<Vec<IndexId>, ()>> {
        let mut unified_dims = Vec::with_capacity(actual_dims.len());
        for (axis, (actual, expected)) in actual_dims.into_iter().zip(expected_dims).enumerate() {
            let Ok(axis) = u32::try_from(axis) else {
                self.incompatible_tensor_index(span);
                return Some(Err(()));
            };
            let mut actual = self.resolve_index(actual);
            // The same compile-time dimension term on both sides (a
            // function's own `N` returned or passed as `N`) is equal by
            // construction. It needs no runtime relation, and it keeps its
            // symbolic identity so the value's type monomorphizes exactly like
            // the declared type. Substituting the formal witness first would
            // rebase it to the carrier's runtime axis and split it from the
            // declared type. A runtime extent still guards its carrier below.
            let declared = self.resolve_index(expected);
            if !self.index_has_runtime_extent(actual) && self.types.index_equals(actual, declared) {
                unified_dims.push(actual);
                continue;
            }
            // Distinct rigid size parameters in a return are not runtime
            // witnesses for one another: the signature promises the same
            // dimension for every instantiation.
            if boundary == ShapeRelationBoundary::FunctionReturn
                && matches!(self.types.get_index(actual), IndexExpr::Param(_))
                && matches!(self.types.get_index(declared), IndexExpr::Param(_))
            {
                self.incompatible_tensor_index(span);
                return Some(Err(()));
            }
            let expected = self.runtime_substitute_shape_params(expected);
            // A symbolic shape written on an actual tensor describes its
            // carrier, but the runtime check must read the carrier passed at
            // this boundary. Rebase dynamic dimensions to the call argument
            // (or returned expression) axis before unification so inferred
            // generic sizes and retained equations have a concrete value
            // source even when the tensor was constructed from a scalar
            // local or an imported generic parameter. The caller's own rigid
            // size parameters are not dynamic: they are the symbolic names
            // the caller's annotations are written in, so they keep their
            // identity instead of becoming the argument's runtime axis.
            let immutable_scalar_binding = boundary == ShapeRelationBoundary::Call
                && self.index_has_immutable_scalar_witness(actual);
            if radix_types::evaluate_index_dimension(actual, self.types)
                .ok()
                .flatten()
                .is_none()
                && !matches!(
                    self.types.get_index(actual),
                    IndexExpr::Infer(_) | IndexExpr::Param(_)
                )
            {
                if immutable_scalar_binding {
                    // Keep a stable immutable scalar witness for generic
                    // shape inference, but still guard the physical carrier
                    // axis against it for every argument at this call.
                    if let Some((runtime_axis, boundary)) = self.runtime_boundary_axis(axis) {
                        self.record_shape_relation(runtime_axis, actual, span, boundary);
                    }
                } else if let Some((runtime_axis, _)) = self.runtime_boundary_axis(axis) {
                    actual = runtime_axis;
                }
            }
            let unified = {
                let mut unifier = self.index_infer.unifier(self.types);
                unifier.unify(actual, expected)
            };
            if let Ok(index) = unified {
                unified_dims.push(index);
            } else {
                if matches!(self.types.get_index(actual), IndexExpr::LengthRange { .. })
                    || matches!(
                        self.types.get_index(expected),
                        IndexExpr::LengthRange { .. }
                    )
                {
                    self.incompatible_tensor_index(span);
                    return Some(Err(()));
                }
                // The unifier can have already bound this dimension's
                // original inference hole while checking an earlier
                // argument. Resolve that binding before retaining a
                // recoverable relation; otherwise the backend receives
                // an Infer node instead of the first argument's witness.
                let expected = self.canonicalize_index(expected);
                // A concrete arithmetic failure is a contradiction, not
                // an unknown runtime relation. In particular, after an
                // earlier argument binds D=5, `D / 2` cannot match a
                // tensor of width 2: exactness must reject at this call.
                if radix_types::evaluate_index_dimension(actual, self.types).is_err()
                    || radix_types::evaluate_index_dimension(expected, self.types).is_err()
                {
                    self.incompatible_tensor_index(span);
                    return Some(Err(()));
                }
                let actual_static = radix_types::evaluate_index_dimension(actual, self.types)
                    .ok()
                    .flatten();
                let expected_static = radix_types::evaluate_index_dimension(expected, self.types)
                    .ok()
                    .flatten();
                if let (Some(left), Some(right)) = (actual_static, expected_static) {
                    if left != right {
                        self.incompatible_tensor_index(span);
                        return Some(Err(()));
                    }
                    unified_dims.push(self.types.intern_index(IndexExpr::Literal(left)));
                    continue;
                }

                // A runtime-sized argument cannot satisfy a fixed call signature:
                // retaining an equality here would leave a runtime shape guard
                // where MIR requires a statically matching call argument type.
                // Ask the caller to make the callee generic over the extent or
                // pass a value whose extent is statically fixed instead.
                if boundary == ShapeRelationBoundary::Call
                    && actual_static.is_none()
                    && expected_static.is_some()
                {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::RuntimeExtentFixedCallUnsupported,
                        span,
                    );
                    return Some(Err(()));
                }

                let (runtime_actual, _) = self.runtime_boundary_axis(axis)?;
                // A value-shape extent (a whole-figura `list<int>` value
                // name) has no scalar read: the producing conversion's
                // runtime count check owns the fact, so no axis equation
                // is retained against it.
                if !self.extent_binding_is_value_shape(expected) {
                    self.record_shape_relation(runtime_actual, expected, span, boundary);
                }
                unified_dims.push(runtime_actual);
            }
        }
        Some(Ok(unified_dims))
    }

    /// Split a known rank into dimensions without resolving substitutions.
    /// Tuples retain their rank (including rank zero for an empty tuple);
    /// scalar dimension forms become rank one. Root holes/unspecified shapes
    /// return `None`, because interpreting them as scalars would invent a rank.
    /// Shape helpers outside this solver reuse it so rank-one scalar forms are
    /// classified in one place.
    pub(super) fn shape_dimensions(shape: IndexId, types: &TypeTable) -> Option<Vec<IndexId>> {
        match types.get_index(shape) {
            IndexExpr::Tuple(dims) => Some(dims.clone()),
            IndexExpr::Literal(_)
            | IndexExpr::Param(_)
            | IndexExpr::Runtime(_)
            | IndexExpr::LengthRange { .. }
            | IndexExpr::Affine { .. }
            | IndexExpr::Divide { .. }
            | IndexExpr::Add { .. }
            | IndexExpr::Subtract { .. }
            | IndexExpr::Scale { .. } => Some(vec![shape]),
            // A root inference hole has unknown rank. Let ordinary inference
            // bind it; never manufacture a rank from a scalar assumption.
            IndexExpr::Infer(_) | IndexExpr::Unspecified => None,
        }
    }

    /// Replace size parameters with witnesses from the active function context.
    ///
    /// At an active call, use binding-based call sources rather than formal
    /// argument ordinals, which would refer to the callee's arguments there.
    /// Otherwise use function-formal sources. Descends only through affine and
    /// exact-division terms, not tuples; absent symbols and other terms retain
    /// their ID. Folding failure returns the original enclosing term without a
    /// diagnostic. May allocate arithmetic terms but does not solve holes.
    pub(super) fn runtime_substitute_shape_params(&mut self, index: IndexId) -> IndexId {
        match self.types.get_index(index).clone() {
            IndexExpr::Param(symbol) => {
                // A formal ordinal at a call boundary denotes the callee's
                // argument, not this function's parameter. Caller size symbols
                // must retain their carrier's binding identity instead.
                let sources = if self.shape_site.call.is_some() {
                    &self.fn_scope.shape_sources.call_sources
                } else {
                    &self.fn_scope.shape_sources.sources
                };
                sources.get(&symbol).copied().unwrap_or(index)
            }
            IndexExpr::Affine { base, offset } => {
                let base = self.runtime_substitute_shape_params(base);
                radix_types::add_index_constant(self.types, base, offset).unwrap_or(index)
            }
            IndexExpr::Divide { numerator, divisor } => {
                let numerator = self.runtime_substitute_shape_params(numerator);
                radix_types::divide_index_exact(self.types, numerator, divisor).unwrap_or(index)
            }
            IndexExpr::Add { lhs, rhs } => {
                let lhs = self.runtime_substitute_shape_params(lhs);
                let rhs = self.runtime_substitute_shape_params(rhs);
                radix_types::add_index_terms(self.types, lhs, rhs).unwrap_or(index)
            }
            IndexExpr::Subtract { lhs, rhs } => {
                let lhs = self.runtime_substitute_shape_params(lhs);
                let rhs = self.runtime_substitute_shape_params(rhs);
                radix_types::subtract_index_terms(self.types, lhs, rhs).unwrap_or(index)
            }
            IndexExpr::Scale { base, factor } => {
                let base = self.runtime_substitute_shape_params(base);
                radix_types::scale_index(self.types, base, factor).unwrap_or(index)
            }
            _ => index,
        }
    }

    /// Diagnose bare value-parameter names in a declared signature's extents.
    ///
    /// `value_param_names` must match the declaration's value-parameter order.
    /// Collects distinct `ScalarParameter` ordinals in the handled type forms
    /// and emits a named diagnostic for each in-range ordinal at `span`.
    /// Missing ordinals are skipped; without an interner the name is `n`.
    /// Does not rewrite the signature or include explicit size parameters.
    /// The set deduplicates ordinals but does not guarantee diagnostic order.
    /// This inspection reads stored terms, not the inference substitution maps.
    pub(crate) fn reject_signature_value_name_extents(
        &mut self,
        ty: TypeId,
        value_param_names: &[radix_lexer::Symbol],
        span: Span,
    ) {
        let mut ordinals = FxHashSet::default();
        collect_value_parameter_extents(
            ty,
            self.types,
            &mut FxHashSet::default(),
            &mut FxHashSet::default(),
            &mut ordinals,
        );
        for ordinal in ordinals {
            let Some(symbol) = value_param_names.get(ordinal as usize).copied() else {
                continue;
            };
            let name = self.interner.map_or_else(
                || "n".to_owned(),
                |interner| interner.resolve(symbol).to_owned(),
            );
            self.invalid_operand_types_with_args(
                radix_diagnostics::DiagnosticId::SignatureExtentBareValueName,
                span,
                &[("param", name)],
            );
        }
    }

    /// Install function-formal size witnesses and dynamic entry equalities.
    ///
    /// `type_params` and `params` must be the active function's declarations,
    /// with parameter bindings/nominal metadata already installed. The caller
    /// sets `current_function_def`, resets the two shape-source maps, and sets
    /// `current_device_function` before entry; `item.rs` restores them later.
    /// Parameter and axis ordinals are zero-based; generic ordinals count both
    /// sorts. Oversized parameter ordinals use `u32::MAX`, while oversized axes
    /// diagnose an incompatible index and stop this installation.
    ///
    /// Registers witnesses, rebinds still-unresolved anonymous dimension holes,
    /// and records first-witness size bindings before checking repeated/affine
    /// dimensions. Only dynamic host entry equations are retained: static extents
    /// rely on typed calls, device functions have no entry-check emission here,
    /// and whole-shape values/non-scalar size terms have no per-axis equation.
    /// Errors leave earlier mutations in place; missing metadata can yield no shapes.
    pub(crate) fn install_function_shape_sources(
        &mut self,
        type_params: &[radix_hir::HirTypeParam],
        params: &[HirParam],
    ) {
        let mut shapes = Vec::new();
        for (parameter, param) in params.iter().enumerate() {
            let mut fields = Vec::new();
            let mut seen = FxHashSet::default();
            let resolved_param_ty = self.resolve_inferred_type(param.ty);
            let optional = param.optional || self.types.nullable_inner(resolved_param_ty).is_some();
            self.collect_tensor_shapes(
                (
                    u32::try_from(parameter).unwrap_or(u32::MAX),
                    param.span,
                    optional,
                ),
                param.ty,
                &mut fields,
                &mut seen,
                &mut shapes,
            );
        }
        // Prefer required tensor parameters/fields over list elements (empty list has none)
        // and over optional/nullable carriers (absent optional has none) when picking N witnesses.
        shapes.sort_by_key(|shape| (shape.optional, shape.element));

        // Witnesses must be installed before repeated dimensions are compared.
        // A direct N or invertible N + offset can supply N; later axes then
        // constrain that same witness instead of creating independent sizes.
        self.install_shape_symbol_witnesses(type_params, params, &shapes);

        for CollectedTensorShape {
            parameter,
            fields,
            shape,
            span,
            element,
            ..
        } in shapes
        {
            // A list's elements need not agree with each other or with the list's first one at
            // entry, and an empty list has no first element to read: no entry equation.
            if element {
                continue;
            }
            let Some(dims) = Self::shape_dimensions(shape, self.types) else {
                continue;
            };
            for (axis, dim) in dims.into_iter().enumerate() {
                let Ok(axis) = u32::try_from(axis) else {
                    self.incompatible_tensor_index(span);
                    return;
                };
                let expected = self.runtime_substitute_shape_params(dim);
                let actual = self
                    .types
                    .intern_index(IndexExpr::Runtime(runtime_formal_axis(
                        parameter, &fields, axis,
                    )));
                // A statically known extent is a compile-time fact, and a
                // non-scalar term (a rank tuple passed as a size argument,
                // `Pondo<[D]>`) has no per-axis equation to check at runtime.
                // Shape holes impose no condition, and a bounded length is
                // retained as a type fact rather than a function-entry guard;
                // its boundary check belongs to conversion lowering.
                // The same holds for a value-shape extent: a whole-figura
                // `list<int>` value name is read by the producing
                // conversion's runtime count check, never per axis.
                // Anonymous shape holes and bounded length ranges are unconstrained at a function
                // boundary; the tensor's actual extent is supplied by its run-time shape rather
                // than an equality check.
                let no_entry_equation = matches!(
                    radix_types::evaluate_index_dimension(expected, self.types),
                    Ok(Some(_)) | Err(radix_types::IndexArithmeticError::NotScalar)
                ) || matches!(
                    self.types.get_index(expected),
                    IndexExpr::Infer(_) | IndexExpr::LengthRange { .. }
                ) || self.extent_binding_is_value_shape(expected);
                if !self.body.posture.is_device_function()
                    && !no_entry_equation
                    && !self.types.index_equals(actual, expected)
                {
                    self.record_shape_relation(
                        actual,
                        expected,
                        span,
                        ShapeRelationBoundary::FunctionEntry,
                    );
                }
            }
        }
    }

    /// Choose the first usable axis witness for each declared size symbol.
    ///
    /// Accepts direct parameters or a single affine offset that can be inverted;
    /// failed inversion is skipped. Anonymous dimension holes that remain
    /// unresolved after root substitution are bound to formal axes; existing
    /// resolved witnesses are not replaced. Stores formal-ordinal witnesses for
    /// the body/entry and binding-based witnesses for nested calls, preventing
    /// the two argument spaces from being confused. `shapes` must come from these
    /// same `params`.
    ///
    /// # Panics
    ///
    /// A recovered generic witness indexes `params` directly by its recorded
    /// parameter ordinal; an out-of-range ordinal panics.
    fn install_shape_symbol_witnesses(
        &mut self,
        type_params: &[radix_hir::HirTypeParam],
        params: &[HirParam],
        shapes: &[CollectedTensorShape],
    ) {
        for CollectedTensorShape {
            parameter,
            fields,
            shape,
            span,
            element,
            ..
        } in shapes
        {
            let Some(dims) = Self::shape_dimensions(*shape, self.types) else {
                continue;
            };
            for (axis, dim) in dims.into_iter().enumerate() {
                let Ok(axis) = u32::try_from(axis) else {
                    self.incompatible_tensor_index(*span);
                    return;
                };
                // Only a dimension still unresolved after root substitution can
                // acquire a formal-axis witness here. The witness names the
                // carrier at entry rather than an unevaluated size expression.
                let resolved = self.resolve_index(dim);
                if let IndexExpr::Infer(var) = self.types.get_index(resolved) {
                    let var = *var;
                    let axis_witness =
                        self.types
                            .intern_index(IndexExpr::Runtime(runtime_formal_axis_of(
                                *parameter, fields, axis, *element,
                            )));
                    self.index_infer.rebind(var, axis_witness);
                }
                let (symbol, offset) = match self.types.get_index(dim).clone() {
                    IndexExpr::Param(symbol) => (symbol, 0),
                    IndexExpr::Affine { base, offset } => match self.types.get_index(base) {
                        IndexExpr::Param(symbol) => (*symbol, offset),
                        _ => continue,
                    },
                    _ => continue,
                };
                let Some(ordinal) = type_params.iter().position(|param| {
                    param.name == symbol && param.kind == radix_syntax::GenericParamKind::Size
                }) else {
                    continue;
                };
                if self.fn_scope.shape_sources.sources.contains_key(&symbol) {
                    continue;
                }
                let Some(inverse) = offset.checked_neg() else {
                    continue;
                };
                let axis_source = runtime_formal_axis_of(*parameter, fields, axis, *element);
                let axis_witness = self.types.intern_index(IndexExpr::Runtime(axis_source));
                let Ok(witness) =
                    radix_types::add_index_constant(self.types, axis_witness, inverse)
                else {
                    continue;
                };
                let binding = params[*parameter as usize].def_id;
                let call_source = if *element {
                    RuntimeExtentId::TensorBindingElementAxis { binding, axis }
                } else if fields.is_empty() {
                    RuntimeExtentId::TensorBindingAxis { binding, axis }
                } else {
                    RuntimeExtentId::TensorFieldAxis {
                        binding,
                        fields: fields.clone(),
                        axis,
                    }
                };
                let call_axis = self.types.intern_index(IndexExpr::Runtime(call_source));
                let Ok(call_witness) =
                    radix_types::add_index_constant(self.types, call_axis, inverse)
                else {
                    continue;
                };
                self.fn_scope.shape_sources.sources.insert(symbol, witness);
                self.fn_scope
                    .shape_sources
                    .call_sources
                    .insert(symbol, call_witness);
                self.record_function_size_binding(
                    u32::try_from(ordinal).unwrap_or(u32::MAX),
                    witness,
                    *span,
                );
            }
        }
    }

    /// Retain the first witness for a generic ordinal in the current function.
    /// A missing function owner is a no-op. `parameter` counts the full generic
    /// descriptor list; repeated occurrences must be checked by shape relations,
    /// not by replacing the already recorded witness.
    fn record_function_size_binding(&mut self, parameter: u32, witness: IndexId, span: Span) {
        let Some(def_id) = self.fn_scope.def_id else {
            return;
        };
        let binding = RuntimeSizeBinding {
            parameter,
            witness,
            span,
        };
        let rows = self
            .shape_obligations
            .function_size_bindings
            .entry(def_id)
            .or_default();
        if !rows.iter().any(|row| row.parameter == parameter) {
            rows.push(binding);
        }
    }

    /// Capture runtime size witnesses separately from generic instance keys.
    ///
    /// `params` is the complete ordered descriptor list, and `shape_vars` maps
    /// size symbols to this call's index witnesses. Records only size-sorted
    /// entries containing runtime leaves after root resolution. Each row uses
    /// its ordinal in the full list (overflow maps to `u32::MAX`); an existing
    /// row for that ordinal is kept rather than replaced.
    ///
    /// Returns the runtime-origin symbols for `generic.rs` to normalize in the
    /// instance key. With no active call, returns an empty set and records
    /// nothing. Empty also means no qualifying witness. May compress index
    /// substitutions, but emits no diagnostic and performs no runtime check.
    pub(crate) fn capture_runtime_call_size_bindings(
        &mut self,
        params: &[radix_types::GenericParamDescriptor],
        shape_vars: &FxHashMap<Symbol, IndexId>,
        span: Span,
    ) -> FxHashSet<Symbol> {
        let Some(call) = self.shape_site.call else {
            return FxHashSet::default();
        };
        let mut runtime_symbols = FxHashSet::default();
        for (ordinal, param) in params.iter().enumerate() {
            if param.sort != GenericParamSort::Size {
                continue;
            }
            let Some(witness) = shape_vars.get(&param.name).copied() else {
                continue;
            };
            let witness = self.resolve_index(witness);
            if !self.index_has_runtime_extent(witness) {
                continue;
            }
            runtime_symbols.insert(param.name);
            let binding = RuntimeSizeBinding {
                parameter: u32::try_from(ordinal).unwrap_or(u32::MAX),
                witness,
                span,
            };
            let rows = self
                .shape_obligations
                .call_size_bindings
                .entry(call)
                .or_default();
            if !rows.iter().any(|row| row.parameter == binding.parameter) {
                rows.push(binding);
            }
        }
        runtime_symbols
    }

    /// Publish call relations with the same solved operands as the final HIR,
    /// and retain in-memory exact host integer intervals on the obligation table.
    /// An inner call can record a relation against an enclosing call's still
    /// open size parameter. By this point later arguments have solved that
    /// hole; handing out the original `Infer` term would lose its witness.
    pub(crate) fn finalize_call_shape_obligations(&mut self) {
        let mut calls = std::mem::take(&mut self.shape_obligations.calls);
        for row in calls.values_mut().flatten() {
            row.left = self.canonicalize_index(row.left);
            row.right = self.canonicalize_index(row.right);
        }
        self.shape_obligations.calls = calls;
        let mut exact_host_exprs = std::mem::take(&mut self.store_state.exact_host_exprs);
        for (hir_id, flow_range) in std::mem::take(&mut self.store_state.flow_expr_ranges) {
            match exact_host_exprs.entry(hir_id) {
                std::collections::hash_map::Entry::Vacant(slot) => {
                    slot.insert(flow_range);
                }
                std::collections::hash_map::Entry::Occupied(mut slot) => {
                    let existing = slot.get();
                    let lo = if existing.lo >= flow_range.lo {
                        existing.lo.clone()
                    } else {
                        flow_range.lo
                    };
                    let hi = if existing.hi <= flow_range.hi {
                        existing.hi.clone()
                    } else {
                        flow_range.hi
                    };
                    // Fail closed when independent interval sources contradict.
                    if lo > hi {
                        slot.remove();
                    } else {
                        slot.insert(radix_types::numeric_range::ExactRange { lo, hi });
                    }
                }
            }
        }
        self.shape_obligations.exact_host_exprs = exact_host_exprs;
        self.shape_obligations.exact_host_locals =
            std::mem::take(&mut self.store_state.exact_host_locals);
    }

    /// Whether a raw index tree contains a runtime-origin leaf.
    ///
    /// Traverses affine, division, and tuple children with cycle protection,
    /// but does not chase inference substitutions. Resolve the root first when
    /// querying an inference witness. A bound hole nested under arithmetic or a
    /// tuple is still inspected as a hole, not its substituted witness; callers
    /// needing that evidence must canonicalize first. `false` does not prove the
    /// term is static: it may still contain parameters or unresolved holes.
    /// No mutation occurs.
    pub(crate) fn index_has_runtime_extent(&self, index: IndexId) -> bool {
        // This is provenance inspection, not solving: revisiting a shared node
        // adds no new evidence and must not loop on a malformed recursive tree.
        fn visit(index: IndexId, types: &TypeTable, seen: &mut FxHashSet<IndexId>) -> bool {
            if !seen.insert(index) {
                return false;
            }
            match types.get_index(index) {
                IndexExpr::Runtime(_) => true,
                IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
                    visit(*base, types, seen)
                }
                IndexExpr::Divide { numerator, .. } => visit(*numerator, types, seen),
                IndexExpr::Tuple(dims) => dims.iter().any(|dim| visit(*dim, types, seen)),
                _ => false,
            }
        }
        visit(index, self.types, &mut FxHashSet::default())
    }

    /// Gather formal tensor-like carriers with parameter ordinal and field path.
    ///
    /// Descends records, applied structs with substituted field types, aliases,
    /// and references; other forms contribute nothing. `seen` tracks only the
    /// active recursion path, so repeated field types still produce distinct
    /// paths. The caller supplies a valid parameter ordinal and output vector;
    /// `fields` is restored after each branch. May allocate substituted types.
    /// In particular, bare nominal structs, tuples, options, and collections of
    /// tensors are not expanded. Empty output does not prove that `ty` contains
    /// no tensors.
    fn collect_tensor_shapes(
        &mut self,
        site: (u32, Span, bool),
        ty: TypeId,
        fields: &mut Vec<Symbol>,
        seen: &mut FxHashSet<TypeId>,
        out: &mut Vec<CollectedTensorShape>,
    ) {
        let (parameter, span, optional) = site;
        let ty = self.resolve_inferred_type(ty);
        // Substitution can rebuild equal index expressions with fresh IDs. Compare
        // applied types semantically as well as by ID to detect a stable re-entry.
        if let Type::Applied(base, _) = self.types.get(ty)
            && matches!(self.types.get(self.resolve_inferred_type(*base)), Type::Struct(_))
            && seen.iter().any(|prior| {
                matches!(self.types.get(*prior), Type::Applied(prior_base, _) if self.resolve_inferred_type(*prior_base) == self.resolve_inferred_type(*base))
                    && self.types.equals(*prior, ty)
            })
        {
            return;
        }
        if let Type::Applied(base, _) = self.types.get(ty)
            && matches!(self.types.get(self.resolve_inferred_type(*base)), Type::Struct(_))
            && (seen.iter().filter(|prior| {
                matches!(self.types.get(**prior), Type::Applied(prior_base, _)
                    if self.resolve_inferred_type(*prior_base) == self.resolve_inferred_type(*base))
            }).count() >= 64 || self.errors.iter().any(|error| {
                error.span == span && error.diagnostic_id == Some(
                    radix_diagnostics::DiagnosticId::InvalidMirAppliedClassFieldMaterializationLimitExceeded)
            }))
        {
            // Refuse rather than silently drop witnesses when expansion does not close.
            let id = radix_diagnostics::DiagnosticId::InvalidMirAppliedClassFieldMaterializationLimitExceeded;
            if !self.errors.iter().any(|error| error.span == span && error.diagnostic_id == Some(id)) {
                self.errors.push(SemanticError::from_id(id, SemanticErrorKind::LoweringError, span));
            }
            return;
        }
        if !seen.insert(ty) {
            return;
        }
        if let Some(inner) = self.types.nullable_inner(ty) {
            self.collect_tensor_shapes((parameter, span, true), inner, fields, seen, out);
            seen.remove(&ty);
            return;
        }
        match self.types.get(ty).clone() {
            Type::Tensor(_, shape)
            | Type::Matrix(_, shape)
            | Type::Sparse(_, shape)
            | Type::Vector(_, shape) => {
                out.push(CollectedTensorShape {
                    parameter,
                    fields: fields.clone(),
                    shape,
                    span,
                    element: false,
                    optional,
                });
            }
            // A list parameter directly holding tensors carries their extent through its first
            // element. Lists nested in records, or inside other lists, carry nothing.
            Type::Array(element) if fields.is_empty() => {
                let element = self.resolve_inferred_type(element);
                if let Type::Tensor(_, shape)
                | Type::Matrix(_, shape)
                | Type::Sparse(_, shape)
                | Type::Vector(_, shape) = self.types.get(element).clone()
                {
                    out.push(CollectedTensorShape {
                        parameter,
                        fields: Vec::new(),
                        shape,
                        span,
                        element: true,
                        optional,
                    });
                }
            }
            Type::Record(record_fields) => {
                for (name, field_ty) in record_fields {
                    fields.push(name);
                    self.collect_tensor_shapes(
                        (parameter, span, optional),
                        field_ty,
                        fields,
                        seen,
                        out,
                    );
                    fields.pop();
                }
            }
            Type::Applied(base, _) => {
                let base = self.resolve_inferred_type(base);
                if let Type::Struct(def_id) = self.types.get(base).clone() {
                    let mut field_types = self
                        .nominals
                        .structs
                        .get(&def_id)
                        .map(|info| {
                            info.fields
                                .iter()
                                .map(|(name, field)| (*name, field.ty, field.optional))
                                .collect::<Vec<_>>()
                        })
                        .unwrap_or_default();
                    // Sort deterministically rather than inheriting `FxHashMap` iteration order.
                    field_types.sort_by_key(|(name, _, field_optional)| (*field_optional, name.0));
                    for (name, field_ty, field_optional) in field_types {
                        let field_ty = self.applied_field_type(ty, def_id, field_ty);
                        fields.push(name);
                        self.collect_tensor_shapes(
                            (parameter, span, optional || field_optional),
                            field_ty,
                            fields,
                            seen,
                            out,
                        );
                        fields.pop();
                    }
                }
            }
            Type::Alias(_, inner) | Type::Ref(_, inner) => {
                self.collect_tensor_shapes((parameter, span, optional), inner, fields, seen, out);
            }
            _ => {}
        }
        // A sibling field with this same type is a different runtime carrier.
        seen.remove(&ty);
    }

    /// Whether a dimension uses a live immutable integer scalar binding.
    /// Single affine/division chains preserve that witness; tuples, parameters,
    /// and other runtime sources do not. No index substitutions are chased.
    /// A declared size witness (`let size C ← unsigned`) also counts: its
    /// dimension identity comes from the declaration, even though the bare
    /// `unsigned` carrier is excluded from the `i64` index gate that governs
    /// ordinary values. Without this admission the call boundary rebases the
    /// dimension to the argument's runtime axis and the inferred generic
    /// extent no longer matches the annotated `size C` on assignment.
    fn index_has_immutable_scalar_witness(&self, index: IndexId) -> bool {
        match self.types.get_index(index) {
            IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(def_id)) => {
                self.lookup_binding(*def_id).is_some_and(|binding| {
                    !binding.mutable
                        && (self.is_index_scalar(self.resolve_inferred_type(binding.ty))
                            || self.is_unsigned_size_witness(
                                *def_id,
                                self.resolve_inferred_type(binding.ty),
                            ))
                })
            }
            IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
                self.index_has_immutable_scalar_witness(*base)
            }
            IndexExpr::Divide { numerator, .. } => {
                self.index_has_immutable_scalar_witness(*numerator)
            }
            _ => false,
        }
    }

    /// Allocate and register a fresh index inference variable in this arena.
    ///
    /// The result has unknown rank until constrained and is local to this
    /// checker/type-table run; it is not an unspecified-shape sentinel. It has
    /// no substitution yet. The caller must keep both the variable counter and
    /// index arena within their `u32` identity ranges; allocation does not return
    /// an exhaustion error.
    ///
    /// # Panics
    ///
    /// Debug builds panic if the arena's `u32` inference-variable counter overflows.
    pub fn fresh_index_hole(&mut self) -> IndexId {
        self.index_infer.fresh_hole(self.types)
    }

    /// Chase root index-hole substitutions, compressing the substitution path.
    ///
    /// `id` must belong to this checker's arena. Nested tuple/arithmetic holes
    /// are not rebuilt; use `canonicalize_index` when those must be reflected.
    /// An unbound root hole or a non-hole returns its own ID, not an error.
    /// Requires acyclic substitutions. This is neither a rank check nor an
    /// arithmetic-validity check; resolving a term does not finalize its shape.
    ///
    /// # Panics
    ///
    /// Panics for invalid arena IDs or an index count that does not fit `u32`.
    pub fn resolve_index(&mut self, id: IndexId) -> IndexId {
        self.index_infer.resolve(self.types, id)
    }

    /// Rebuild an index tree with current substitutions at every child.
    ///
    /// Uses `resolve_index`'s arena requirements and panic conditions. May
    /// allocate tuple/arithmetic terms and fold arithmetic; invalid folding
    /// retains a term for later validation rather than reporting an error.
    /// Remaining holes are allowed, so this is not index finalization.
    pub fn canonicalize_index(&mut self, id: IndexId) -> IndexId {
        self.index_infer.canonicalize(self.types, id)
    }

    /// Test whether root resolution still yields an inference hole.
    /// Uses `resolve_index`'s arena/panic contract and path-compression effects.
    /// Does not inspect compound children; an unspecified shape is not a hole.
    pub fn is_unresolved_index_hole(&mut self, id: IndexId) -> bool {
        self.index_infer.is_unresolved_hole(self.types, id)
    }

    /// Test for unbound inference holes anywhere in an index tree.
    /// Resolves each visited term and descends tuples, affine terms, and exact
    /// division, with `resolve_index`'s arena/panic contract. Unspecified shapes,
    /// rigid parameters, and runtime extents alone return `false`.
    pub fn index_contains_unresolved_hole(&mut self, id: IndexId) -> bool {
        self.index_infer.contains_unresolved_hole(self.types, id)
    }

    /// Apply strict or broadcast constraints in slice order without diagnostics.
    ///
    /// All terms must use this checker's arena and satisfy `resolve_index`'s
    /// requirements. Returns `true` for an empty slice or if every constraint
    /// succeeds. On failure, continues attempting later constraints and returns
    /// `false`; substitutions and arena allocations are not rolled back. Broadcast
    /// result shapes are discarded; use `constrain_index_broadcast` if the caller
    /// needs the resulting shape rather than just constraint acceptance.
    pub fn solve_index_constraints(&mut self, constraints: &[IndexConstraint]) -> bool {
        self.index_infer.solve_constraints(self.types, constraints)
    }

    /// Require strict shape equality and diagnose failure at `span`.
    ///
    /// Inputs follow `solve_index_constraints`'s arena/panic contract. Equal
    /// ranks and compatible dimensions are required; no broadcasting or runtime
    /// obligation is introduced. Failure appends one incompatible-index
    /// diagnostic and retains any partial inference changes.
    pub fn constrain_index_equal(&mut self, a: IndexId, b: IndexId, span: Span) {
        if !self.solve_index_constraints(&[IndexConstraint::Equal(a, b)]) {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::IncompatibleTensorIndex,
                span,
            );
        }
    }

    /// Unify tuple shapes by trailing-axis alignment and size-one stretching.
    ///
    /// Missing leading tuple axes act as literal one, and empty tuples have rank
    /// zero. Stretching does not apply to unequal standalone scalar dimensions
    /// or a scalar/tuple pair. A root `Unspecified` accepts the other operand;
    /// root holes bind normally. This delegates the core unifier's structural
    /// rules, not a general algebraic equivalence or dynamic broadcast check.
    ///
    /// Inputs use this checker's arena and `resolve_index`'s requirements.
    /// Returns the broadcast index on success; `None` appends one
    /// incompatible-index diagnostic at `span`. Inference changes and arena
    /// allocations survive failure. No runtime shape relation is recorded.
    pub fn constrain_index_broadcast(
        &mut self,
        a: IndexId,
        b: IndexId,
        span: Span,
    ) -> Option<IndexId> {
        let mut unifier = self.index_infer.unifier(self.types);
        if let Ok(result) = unifier.unify_broadcast(a, b) {
            Some(result)
        } else {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::IncompatibleTensorIndex,
                span,
            );
            None
        }
    }

    /// Test selected tensor/collection shape slots for missing index evidence.
    ///
    /// Resolves the type root, then handles `Tensor`, bounded text/ASCII/bytes,
    /// and bounded arrays only. Root `Unspecified` also counts as unresolved;
    /// otherwise nested inference holes decide the result. Other types return
    /// `false`, including vector/matrix/sparse forms and bounded queues/stacks.
    /// This is not a general recursive type-completeness check. `ty` must use
    /// this arena; inspected indices follow `resolve_index`'s panic contract.
    /// A `false` result does not establish static extents or valid arithmetic:
    /// runtime sources and rigid symbolic parameters are not inference holes.
    pub fn tensor_shape_has_unresolved_hole(&mut self, ty: TypeId) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        let capacity = match self.types.get(resolved) {
            Type::Tensor(_, shape) => *shape,
            Type::BoundedAscii { capacity }
            | Type::BoundedString { capacity }
            | Type::BoundedBytes { capacity }
            | Type::Pages { count: capacity }
            | Type::BoundedArray { capacity, .. } => *capacity,
            _ => return false,
        };
        let capacity = self.resolve_index(capacity);
        if matches!(self.types.get_index(capacity), IndexExpr::Unspecified) {
            return true;
        }
        self.index_contains_unresolved_hole(capacity)
    }
}

/// The formal axis source of a tensor reached through a list parameter's first element when
/// `element` is set, otherwise [`runtime_formal_axis`]. A list element carries no field path.
fn runtime_formal_axis_of(
    parameter: u32,
    fields: &[Symbol],
    axis: u32,
    element: bool,
) -> RuntimeExtentId {
    if element {
        RuntimeExtentId::FunctionParameterElementAxis { parameter, axis }
    } else {
        runtime_formal_axis(parameter, fields, axis)
    }
}

/// Construct a zero-based formal-parameter axis source with an optional field
/// path. An empty path names the parameter itself. Does not allocate an index
/// or validate the ordinals; consumers interpret them in the owning signature.
fn runtime_formal_axis(parameter: u32, fields: &[Symbol], axis: u32) -> RuntimeExtentId {
    if fields.is_empty() {
        RuntimeExtentId::FunctionParameterAxis { parameter, axis }
    } else {
        RuntimeExtentId::FunctionParameterFieldAxis {
            parameter,
            fields: fields.to_vec(),
            axis,
        }
    }
}

/// Gather value-parameter ordinals from a signature type's handled extents.
/// `ScalarParameter` denotes a signature value name; generic sizes use `Param`
/// and declared size bindings use `ScalarBinding`, which are not collected.
/// Nominal definitions and unmatched type forms are not expanded. The visited
/// sets prevent repeated arena traversal and `out` deduplicates ordinals.
fn collect_value_parameter_extents(
    ty: TypeId,
    types: &TypeTable,
    seen_types: &mut FxHashSet<TypeId>,
    seen_indices: &mut FxHashSet<IndexId>,
    out: &mut FxHashSet<u32>,
) {
    if !seen_types.insert(ty) {
        return;
    }
    let check_type = |ty: TypeId,
                      seen_types: &mut FxHashSet<TypeId>,
                      seen_indices: &mut FxHashSet<IndexId>,
                      out: &mut FxHashSet<u32>| {
        collect_value_parameter_extents(ty, types, seen_types, seen_indices, out);
    };
    let check_index =
        |id: IndexId, seen_indices: &mut FxHashSet<IndexId>, out: &mut FxHashSet<u32>| {
            collect_value_parameter_extents_in_index(id, types, seen_indices, out);
        };

    match types.get(ty) {
        Type::Array(inner)
        | Type::Queue(inner)
        | Type::Stack(inner)
        | Type::Set(inner)
        | Type::Promise(inner)
        | Type::Cursor(inner)
        | Type::Atomic(inner)
        | Type::Complex(inner)
        | Type::Range(inner, _)
        | Type::Option(inner)
        | Type::Ref(_, inner)
        | Type::Alias(_, inner) => check_type(*inner, seen_types, seen_indices, out),
        Type::Heap {
            element, capacity, ..
        } => {
            if let Some(capacity) = capacity {
                check_index(*capacity, seen_indices, out);
            }
            check_type(*element, seen_types, seen_indices, out);
        }
        Type::BoundedArray { element, capacity }
        | Type::BoundedQueue { element, capacity }
        | Type::BoundedStack { element, capacity } => {
            check_index(*capacity, seen_indices, out);
            check_type(*element, seen_types, seen_indices, out);
        }
        Type::BoundedString { capacity }
        | Type::BoundedAscii { capacity }
        | Type::BoundedBytes { capacity }
        | Type::Pages { count: capacity } => {
            check_index(*capacity, seen_indices, out);
        }
        Type::SymbolicFloat { sign, exp, mant } => {
            check_index(*sign, seen_indices, out);
            check_index(*exp, seen_indices, out);
            check_index(*mant, seen_indices, out);
        }
        Type::SymbolicSigned { width }
        | Type::SymbolicUnsigned { width }
        | Type::SymbolicBits { width } => {
            check_index(*width, seen_indices, out);
        }
        Type::SymbolicDecimal { width, scale } => {
            check_index(*width, seen_indices, out);
            check_index(*scale, seen_indices, out);
        }
        Type::Map(key, value) | Type::Ledger(key, value) => {
            check_type(*key, seen_types, seen_indices, out);
            check_type(*value, seen_types, seen_indices, out);
        }
        Type::Record(fields) => {
            for field in fields.values() {
                check_type(*field, seen_types, seen_indices, out);
            }
        }
        Type::PromiseFailable(success, alternate) | Type::AsyncCursor(success, alternate) => {
            check_type(*success, seen_types, seen_indices, out);
            check_type(*alternate, seen_types, seen_indices, out);
        }
        Type::Tensor(element, shape)
        | Type::Vector(element, shape)
        | Type::Matrix(element, shape)
        | Type::Sparse(element, shape) => {
            check_index(*shape, seen_indices, out);
            check_type(*element, seen_types, seen_indices, out);
        }
        Type::Func(signature) => {
            for param in &signature.params {
                check_type(param.ty, seen_types, seen_indices, out);
            }
            check_type(signature.ret, seen_types, seen_indices, out);
            if let Some(err) = signature.err {
                check_type(err, seen_types, seen_indices, out);
            }
        }
        Type::Applied(base, args) => {
            check_type(*base, seen_types, seen_indices, out);
            for arg in args {
                match arg {
                    radix_types::AppliedArg::Type(ty) => {
                        check_type(*ty, seen_types, seen_indices, out);
                    }
                    radix_types::AppliedArg::Size(index) => check_index(*index, seen_indices, out),
                    radix_types::AppliedArg::Policy(_) => {}
                }
            }
        }
        Type::Union(members) | Type::Intersection(members) | Type::Tuple(members) => {
            for member in members {
                check_type(*member, seen_types, seen_indices, out);
            }
        }
        _ => {}
    }
}

/// Collect `ScalarParameter` leaves through tuple/affine/division terms.
/// `seen_indices` and `out` are shared by the enclosing type traversal; scalar
/// binding and tensor-axis runtime sources deliberately do not name signature
/// value-parameter dependencies for this diagnostic.
fn collect_value_parameter_extents_in_index(
    id: IndexId,
    types: &TypeTable,
    seen_indices: &mut FxHashSet<IndexId>,
    out: &mut FxHashSet<u32>,
) {
    if !seen_indices.insert(id) {
        return;
    }
    match types.get_index(id) {
        IndexExpr::Runtime(RuntimeExtentId::ScalarParameter { parameter }) => {
            out.insert(*parameter);
        }
        IndexExpr::Tuple(dims) => {
            for dim in dims {
                collect_value_parameter_extents_in_index(*dim, types, seen_indices, out);
            }
        }
        IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
            collect_value_parameter_extents_in_index(*base, types, seen_indices, out);
        }
        IndexExpr::Divide { numerator, .. } => {
            collect_value_parameter_extents_in_index(*numerator, types, seen_indices, out);
        }
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            collect_value_parameter_extents_in_index(*lhs, types, seen_indices, out);
            collect_value_parameter_extents_in_index(*rhs, types, seen_indices, out);
        }
        _ => {}
    }
}

#[cfg(test)]
#[path = "index_infer_recursive_test.rs"]
mod recursive_shape_tests;
