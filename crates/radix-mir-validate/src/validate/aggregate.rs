//! Aggregate construction, closure values, and optional call-result destination checks.
//!
//! Statement and value validation pass a function scope, MIR operands/types, and an enclosing
//! source span; the runtime-call checks also use the destination helpers here. Checks read the
//! context's type arena, struct/variant schemas, generic parameters, optional-field sets, and
//! closure-environment metadata. Operand/place validity and generic instantiation come from
//! `value`; assignability and projection come from `type_checks`. Construct destinations
//! themselves are compared with the aggregate type by `stmt`.
//!
//! Producers must keep arena IDs and schemas coherent, positional payloads in declared order,
//! and value operands within the scope established by the current block. Most aggregate-kind
//! checks inspect the outer semantic type directly, without peeling aliases or references;
//! enum parent lookup and point aggregates are exceptions. These methods append errors rather than repairing MIR
//! or returning a proof; only `validator` decides whether the complete program passed.
//!
//! Independent checks usually continue, but an unusable shape/schema can stop a subcheck, and
//! the ordered-variant path tolerates absent payload metadata. No program code executes and no
//! files or processes are accessed. Destination checks may extend caller-owned generic/shape
//! bindings, even on failure; program/context structure stays read-only. A successful check
//! does not establish runtime capacity, nonzero interval steps, or closure capture lifetimes.

use super::{
    FunctionScope, GenericTypeBindings, MirValidationError, NAMED_AGGREGATE_MISSING_REQUIRED_FIELD,
    Validator,
};
use crate::generic::{MirPolicyBindings, MirShapeBindings};
use crate::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirClosureEnvironmentId,
    MirClosureValue, MirConstant, MirGenericBindings, MirKeyValueOperand, MirNamedOperand,
    MirOperand, MirPlace, MirType,
};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::DefId;
use radix_lexer::{Span, Symbol};
use radix_types::{IndexExpr, IndexId, Primitive, RuntimeExtentId, Type};

#[derive(Clone, Copy)]
enum EmptyOnlyAggregate {
    Tensor,
    SparseTensor,
    Pages,
}

impl EmptyOnlyAggregate {
    fn non_empty_message(self) -> &'static str {
        match self {
            Self::Tensor => "tensor aggregate construction supports only vacua in MIR",
            Self::SparseTensor => "sparse tensor aggregate construction supports only vacua in MIR",
            Self::Pages => "pages aggregate construction supports only zero-init in MIR",
        }
    }

    fn type_mismatch_message(self) -> &'static str {
        match self {
            Self::Tensor => "tensor aggregate type is not tensor",
            Self::SparseTensor => "sparse tensor aggregate type is not sparsa",
            Self::Pages => "pages aggregate type is not pages",
        }
    }

    fn matches_type(self, ty: &Type) -> bool {
        match self {
            Self::Tensor => matches!(ty, Type::Tensor(_, _)),
            Self::SparseTensor => matches!(ty, Type::Sparse(_, _)),
            Self::Pages => matches!(ty, Type::Pages { .. }),
        }
    }
}

#[derive(Clone, Copy)]
enum NamedAggregateTarget {
    Struct(DefId),
    Variant(DefId),
}

#[derive(Clone, Copy)]
struct OrderedItemErrors {
    mismatch: &'static str,
    spread: &'static str,
}

fn unpack_aggregate_item(item: &MirAggregateItem) -> (&MirOperand, bool) {
    match item {
        MirAggregateItem::Operand(value) => (value, false),
        MirAggregateItem::Spread(value) => (value, true),
    }
}

impl Validator<'_, '_> {
    /// Check an aggregate's declared type, payload form, arity, and applicable element contracts.
    ///
    /// `scope` supplies function-local storage/value IDs and the program's function index;
    /// `span` is used for aggregate and operand failures. Errors accumulate without changing
    /// the aggregate. Unsupported spreads and kind/payload-form mismatches are rejected, but
    /// this is not a general collection-capacity or runtime-shape proof. The caller separately
    /// checks that the construction destination accepts `aggregate.ty`. Element conversions
    /// are not inserted: collection and nominal-field paths use the common literal exceptions
    /// (integer range, ASCII-to-character, and policy-float kinds), whereas tuples and structural
    /// records use ordinary assignability only. Policy-float admission does not prove that the
    /// literal is finite or exactly representable in the destination width.
    pub(crate) fn validate_aggregate(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        aggregate: &MirAggregate,
        span: Span,
    ) {
        self.validate_mir_type(aggregate.ty, span);
        match (&aggregate.kind, &aggregate.fields) {
            (MirAggregateKind::Tuple, MirAggregateFields::Ordered(items)) => {
                self.validate_tuple_aggregate(scope, aggregate.ty, items, span);
            }
            (MirAggregateKind::Tensor, MirAggregateFields::Ordered(items)) => {
                self.validate_empty_only_aggregate(
                    EmptyOnlyAggregate::Tensor,
                    aggregate.ty,
                    items,
                    span,
                );
            }
            (MirAggregateKind::SparseTensor, MirAggregateFields::Ordered(items)) => {
                self.validate_empty_only_aggregate(
                    EmptyOnlyAggregate::SparseTensor,
                    aggregate.ty,
                    items,
                    span,
                );
            }
            (MirAggregateKind::Pages, MirAggregateFields::Ordered(items)) => {
                self.validate_empty_only_aggregate(
                    EmptyOnlyAggregate::Pages,
                    aggregate.ty,
                    items,
                    span,
                );
            }
            (MirAggregateKind::Complex, MirAggregateFields::Ordered(items)) => {
                self.validate_complex_aggregate(scope, aggregate.ty, items, span);
            }
            (MirAggregateKind::Point, MirAggregateFields::Ordered(items)) => {
                self.validate_point_aggregate(scope, aggregate.ty, items, span);
            }
            (MirAggregateKind::Interval { .. }, MirAggregateFields::Ordered(items)) => {
                self.validate_interval_aggregate(scope, aggregate.ty, items, span);
            }
            (MirAggregateKind::Vector, MirAggregateFields::Ordered(items)) => {
                self.validate_vector_aggregate(scope, aggregate.ty, items, span);
            }
            (MirAggregateKind::Matrix, MirAggregateFields::Ordered(items)) => {
                self.validate_matrix_aggregate(scope, aggregate.ty, items, span);
            }
            (
                MirAggregateKind::Array | MirAggregateKind::Set,
                MirAggregateFields::Ordered(items),
            ) => {
                self.validate_ordered_collection_aggregate(
                    scope,
                    &aggregate.kind,
                    aggregate.ty,
                    items,
                    span,
                );
            }
            (MirAggregateKind::Map, MirAggregateFields::Keyed(items)) => {
                self.validate_map_aggregate(scope, aggregate.ty, items, span);
            }
            (MirAggregateKind::Record, MirAggregateFields::Named(items)) => {
                self.validate_record_aggregate(scope, aggregate.ty, items, span);
            }
            (
                MirAggregateKind::ClosureEnvironment(environment_id),
                MirAggregateFields::Named(items),
            ) => {
                self.validate_closure_environment_aggregate(scope, *environment_id, items, span);
            }
            (MirAggregateKind::Struct(def_id), MirAggregateFields::Named(items)) => {
                self.validate_struct_aggregate(scope, *def_id, aggregate.ty, items, span);
            }
            (MirAggregateKind::EnumVariant(def_id), MirAggregateFields::Named(items)) => {
                self.validate_named_variant_aggregate(scope, *def_id, aggregate.ty, items, span);
            }
            (MirAggregateKind::EnumVariant(def_id), MirAggregateFields::Ordered(items)) => {
                self.validate_ordered_variant_aggregate(scope, *def_id, aggregate.ty, items, span);
            }
            (MirAggregateKind::SharedCell, MirAggregateFields::Ordered(items)) => {
                self.validate_shared_cell_aggregate(scope, aggregate.ty, items, span);
            }
            _ => self.error(
                span,
                "aggregate payload shape does not match aggregate kind",
            ),
        }
    }

    fn validate_tuple_aggregate(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        aggregate_ty: MirType,
        items: &[MirAggregateItem],
        span: Span,
    ) {
        let Type::Tuple(elements) = self.type_kind(aggregate_ty) else {
            self.error(span, "tuple aggregate type is not tuple");
            return;
        };
        let elem_tys = elements.clone();
        if items.len() != elem_tys.len() {
            self.error(
                span,
                format!(
                    "tuple aggregate element count {} does not match tuple arity {}",
                    items.len(),
                    elem_tys.len()
                ),
            );
        }
        // Arity failure must not hide invalid operands, including any excess items.
        // Only positions with a declared element type can receive a type comparison.
        for (i, item) in items.iter().enumerate() {
            let (value, is_spread) = unpack_aggregate_item(item);
            let value_ty = self.validate_operand(scope, value, span);
            if is_spread {
                self.error(span, "tuple aggregate spread is unsupported");
                continue;
            }
            if let (Some(value_ty), Some(&expected_ty)) = (value_ty, elem_tys.get(i)) {
                self.require_assignable(
                    value_ty,
                    MirType::semantic(expected_ty),
                    span,
                    "tuple aggregate element type mismatch",
                );
            }
        }
    }

    fn validate_point_aggregate(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        aggregate_ty: MirType,
        items: &[MirAggregateItem],
        span: Span,
    ) {
        let Some(peeled) = self.peel_aliases(aggregate_ty.semantic_id()) else {
            self.error(span, "point aggregate type contains a cyclic type alias");
            return;
        };
        let Type::Point(space_ref) = self.context.types.get(peeled).clone() else {
            self.error(span, "point aggregate type is not point");
            return;
        };
        let mut scratch = self.context.types.as_table().clone();
        if matches!(
            radix_types::space_mapping::mapping_operands(&space_ref, &mut scratch),
            Ok(Some(_))
        ) || radix_types::space_mapping::is_direct_relation_ref(
            &space_ref,
            self.context.types.as_table(),
        ) || radix_types::space_mapping::is_product_binder_ref(
            &space_ref,
            self.context.types.as_table(),
        ) {
            self.validate_mapping_point_aggregate(scope, items, span);
            return;
        }
        if let Some([base_ty, member_ty]) =
            self.context.types.dependent_sum_point_fields(&space_ref)
        {
            if items.len() != 2 {
                self.error(
                    span,
                    "dependent sum point aggregate expects base and member",
                );
            }
            for (index, item) in items.iter().enumerate() {
                let (operand, spread) = unpack_aggregate_item(item);
                let found = self.validate_operand(scope, operand, span);
                if spread {
                    self.error(span, "dependent sum point aggregate spread is unsupported");
                }
                let expected = match index {
                    0 => Some(MirType::semantic(base_ty)),
                    1 => Some(MirType::semantic(member_ty)),
                    _ => None,
                };
                if let (Some(found), Some(expected)) = (found, expected) {
                    self.require_assignable(
                        found,
                        expected,
                        span,
                        "dependent sum point aggregate field type mismatch",
                    );
                }
            }
            return;
        }
        let Some(axis_tys): Option<Vec<MirType>> =
            self.context.types.space_ref_axes(&space_ref).map(|axes| {
                axes.into_iter()
                    .map(|(_, ty)| MirType::semantic(ty))
                    .collect()
            })
        else {
            self.error(span, "point aggregate is missing space domain metadata");
            return;
        };
        if items.len() != axis_tys.len() {
            self.error(
                span,
                format!(
                    "point aggregate coordinate count {} does not match space rank {}",
                    items.len(),
                    axis_tys.len()
                ),
            );
        }
        for (i, item) in items.iter().enumerate() {
            let (value, is_spread) = unpack_aggregate_item(item);
            let value_ty = self.validate_operand(scope, value, span);
            if is_spread {
                self.error(span, "point aggregate spread is unsupported");
                continue;
            }
            if let (Some(value_ty), Some(&expected_ty)) = (value_ty, axis_tys.get(i)) {
                self.require_assignable(
                    value_ty,
                    expected_ty,
                    span,
                    "point aggregate coordinate type mismatch",
                );
            }
        }
    }

    fn validate_mapping_point_aggregate(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        items: &[MirAggregateItem],
        span: Span,
    ) {
        if items.len() != 2 {
            self.error(span, "mapping point aggregate expects tag and ordinal");
        }
        let inf = self
            .context
            .types
            .as_table()
            .find_sized_numeric(Primitive::Int, radix_types::NumericWidth::Inf);
        for (index, item) in items.iter().enumerate() {
            let (operand, spread) = unpack_aggregate_item(item);
            let found = self.validate_operand(scope, operand, span);
            if spread {
                self.error(span, "mapping point aggregate spread is unsupported");
            }
            let expected = match index {
                0 => Some(self.primitive(Primitive::Int)),
                1 => inf.map(MirType::semantic),
                _ => None,
            };
            if let (Some(found), Some(expected)) = (found, expected) {
                self.require_assignable_or_fitting_constant(
                    operand,
                    found,
                    expected,
                    span,
                    "mapping point aggregate field type mismatch",
                );
            }
        }
        if inf.is_none() {
            self.error(span, "mapping point aggregate inf type is missing");
        }
    }

    fn validate_empty_only_aggregate(
        &mut self,
        kind: EmptyOnlyAggregate,
        aggregate_ty: MirType,
        items: &[MirAggregateItem],
        span: Span,
    ) {
        // Dense/sparse tensor data ops and zero-init bit blocks have separate MIR forms;
        // this aggregate path admits only an empty construction marker, not an element list.
        if !items.is_empty() {
            self.error(span, kind.non_empty_message());
        }
        if !kind.matches_type(self.type_kind(aggregate_ty)) {
            self.error(span, kind.type_mismatch_message());
        }
    }

    fn validate_complex_aggregate(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        aggregate_ty: MirType,
        items: &[MirAggregateItem],
        span: Span,
    ) {
        let Some(component) = self
            .context
            .types
            .complex_component(aggregate_ty.semantic_id())
        else {
            self.error(span, "complex aggregate type is not complex");
            return;
        };
        if items.len() != 2 {
            self.error(
                span,
                "complex aggregate construction expects exactly 2 items (re, im)",
            );
            return;
        }
        let component_ty = MirType::semantic(component);
        for item in items {
            let MirAggregateItem::Operand(operand) = item else {
                self.error(
                    span,
                    "complex aggregate construction does not admit spreads",
                );
                continue;
            };
            if let Some(op_ty) = self.validate_operand(scope, operand, span) {
                self.require_assignable(
                    op_ty,
                    component_ty,
                    span,
                    "complex aggregate component type mismatch",
                );
            }
        }
    }

    fn validate_interval_aggregate(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        aggregate_ty: MirType,
        items: &[MirAggregateItem],
        span: Span,
    ) {
        let Type::Range(element, _) = self.type_kind(aggregate_ty) else {
            self.error(span, "interval aggregate type is not interval");
            return;
        };
        let element = MirType::semantic(*element);
        if !matches!(items.len(), 2 | 3) {
            self.error(
                span,
                "interval aggregate requires two bounds and an optional step",
            );
        }
        // The optional third operand is a window step; it is numeric,
        // not an element of the interval.
        let (bounds, step) = items.split_at(items.len().min(2));
        for item in bounds {
            let MirAggregateItem::Operand(bound) = item else {
                self.error(span, "interval aggregate bound cannot spread");
                continue;
            };
            if let Some(bound_ty) = self.validate_operand(scope, bound, span) {
                // Stepped windows often keep a sized-integer element (from an
                // `i32` end) while a literal start still carries the default
                // `numerus` type; admit range-fitting constants the same way
                // shared-cell and vector aggregates do.
                self.require_assignable_or_fitting_constant(
                    bound,
                    bound_ty,
                    element,
                    span,
                    "interval aggregate bound type mismatch",
                );
            }
        }
        if let Some(step) = step.first() {
            self.validate_interval_step(scope, step, span);
        }
    }

    fn validate_vector_aggregate(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        aggregate_ty: MirType,
        items: &[MirAggregateItem],
        span: Span,
    ) {
        let (element_ty, expected_len) =
            if let Type::Vector(inner, width) = self.type_kind(aggregate_ty) {
                let element_ty = MirType::semantic(*inner);
                let width = *width;
                (Some(element_ty), self.resolve_vector_width(width, span))
            } else {
                self.error(span, "vector aggregate type is not vector");
                (None, None)
            };
        if let Some(expected_len) = expected_len
            && items.len() != expected_len
        {
            self.error(span, "vector aggregate element count does not match width");
        }
        self.validate_homogeneous_ordered_items(
            scope,
            items,
            element_ty,
            OrderedItemErrors {
                mismatch: "vector aggregate element type mismatch",
                spread: "vector aggregate spread is unsupported",
            },
            span,
        );
    }

    fn resolve_vector_width(&mut self, width: IndexId, span: Span) -> Option<usize> {
        // Width must be a literal here: unlike a runtime-length collection, a vector
        // constructor fixes the number of lanes before any execution consumer sees it.
        let IndexExpr::Literal(value) = self.context.types.get_index(width) else {
            self.error(span, "vector aggregate width is not a literal");
            return None;
        };
        let Ok(value) = usize::try_from(*value) else {
            self.error(span, "vector aggregate width does not fit this target");
            return None;
        };
        Some(value)
    }

    fn validate_matrix_aggregate(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        aggregate_ty: MirType,
        items: &[MirAggregateItem],
        span: Span,
    ) {
        let (element_ty, expected_len) =
            if let Type::Matrix(inner, shape) = self.type_kind(aggregate_ty) {
                let element_ty = MirType::semantic(*inner);
                let shape = *shape;
                (
                    Some(element_ty),
                    self.resolve_matrix_element_count(shape, span),
                )
            } else {
                self.error(span, "matrix aggregate type is not matrix");
                (None, None)
            };
        if let Some(expected_len) = expected_len
            && items.len() != expected_len
        {
            self.error(span, "matrix aggregate element count does not match shape");
        }
        self.validate_homogeneous_ordered_items(
            scope,
            items,
            element_ty,
            OrderedItemErrors {
                mismatch: "matrix aggregate element type mismatch",
                spread: "matrix aggregate spread is unsupported",
            },
            span,
        );
    }

    fn resolve_matrix_element_count(&mut self, shape: IndexId, span: Span) -> Option<usize> {
        let Some((rows, columns)) =
            crate::matrix_shape::literal_matrix_shape(shape, self.context.types.as_table())
        else {
            self.error(span, "matrix aggregate shape is not literal");
            return None;
        };
        Some(usize::from(rows) * usize::from(columns))
    }

    fn validate_homogeneous_ordered_items(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        items: &[MirAggregateItem],
        element_ty: Option<MirType>,
        errors: OrderedItemErrors,
        span: Span,
    ) {
        for item in items {
            let (value, is_spread) = unpack_aggregate_item(item);
            let value_ty = self.validate_operand(scope, value, span);
            if is_spread {
                self.error(span, errors.spread);
                continue;
            }
            if let (Some(value_ty), Some(element_ty)) = (value_ty, element_ty) {
                self.require_assignable_or_fitting_constant(
                    value,
                    value_ty,
                    element_ty,
                    span,
                    errors.mismatch,
                );
            }
        }
    }

    fn validate_ordered_collection_aggregate(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        kind: &MirAggregateKind,
        aggregate_ty: MirType,
        items: &[MirAggregateItem],
        span: Span,
    ) {
        if matches!(self.type_kind(aggregate_ty), Type::Heap { .. })
            && (!matches!(kind, MirAggregateKind::Array) || !items.is_empty())
        {
            self.error(
                span,
                "heap aggregate construction requires an empty array payload",
            );
            return;
        }
        let element_ty = self.collection_element_type(kind, aggregate_ty, span);
        for item in items {
            let (value, is_spread) = unpack_aggregate_item(item);
            let value_ty = self.validate_operand(scope, value, span);
            if is_spread {
                self.validate_collection_spread(kind, aggregate_ty, element_ty, value_ty, span);
            } else if let (Some(value_ty), Some(element_ty)) = (value_ty, element_ty) {
                self.require_assignable_or_fitting_constant(
                    value,
                    value_ty,
                    element_ty,
                    span,
                    "aggregate element type mismatch",
                );
            }
        }
    }

    fn collection_element_type(
        &mut self,
        kind: &MirAggregateKind,
        aggregate_ty: MirType,
        span: Span,
    ) -> Option<MirType> {
        // This shared path checks element types, not collection capacities or set
        // uniqueness. It admits all the listed collection types for either kind.
        match self.type_kind(aggregate_ty) {
            Type::Array(inner)
            | Type::BoundedArray { element: inner, .. }
            | Type::RangedArray { element: inner, .. }
            | Type::Queue(inner)
            | Type::BoundedQueue { element: inner, .. }
            | Type::Stack(inner)
            | Type::BoundedStack { element: inner, .. }
            | Type::Heap { element: inner, .. }
            | Type::Set(inner) => Some(MirType::semantic(*inner)),
            Type::Primitive(Primitive::Value) if matches!(kind, MirAggregateKind::Array) => {
                // Dynamic array elements have no single expected static type, but
                // their operands must still be valid in the current function scope.
                None
            }
            _ => {
                self.error(
                    span,
                    "ordered collection aggregate type is not array, queue, stack, or set",
                );
                None
            }
        }
    }

    fn validate_collection_spread(
        &mut self,
        kind: &MirAggregateKind,
        aggregate_ty: MirType,
        element_ty: Option<MirType>,
        value_ty: Option<MirType>,
        span: Span,
    ) {
        if matches!(kind, MirAggregateKind::Set) {
            self.error(span, "set aggregate spread is unsupported");
            return;
        }
        let Some(value_ty) = value_ty else {
            return;
        };
        // A spread contributes elements, not the source's capacity.
        // Comparing whole bounded-array types would reject a compatible
        // element stream merely because its literal capacity differs.
        let spread_element = match self.type_kind(value_ty) {
            Type::Array(inner)
            | Type::BoundedArray { element: inner, .. }
            | Type::RangedArray { element: inner, .. }
                if matches!(kind, MirAggregateKind::Array) =>
            {
                Some(MirType::semantic(*inner))
            }
            _ => None,
        };
        match (spread_element, element_ty) {
            (Some(spread_element), Some(element_ty)) => {
                self.require_assignable(
                    spread_element,
                    element_ty,
                    span,
                    "aggregate spread type mismatch",
                );
            }
            _ => self.require_assignable(
                value_ty,
                aggregate_ty,
                span,
                "aggregate spread type mismatch",
            ),
        }
    }

    fn validate_map_aggregate(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        aggregate_ty: MirType,
        items: &[MirKeyValueOperand],
        span: Span,
    ) {
        let (key_ty, value_ty) = match self.type_kind(aggregate_ty) {
            Type::Map(key, value) | Type::Ledger(key, value) => (
                Some(MirType::semantic(*key)),
                Some(MirType::semantic(*value)),
            ),
            // Dynamic map-like values have no static key/value contract here; their
            // operands still need valid IDs and projections, so keep the common walk.
            Type::Primitive(Primitive::Value | Primitive::Json) => (None, None),
            _ => {
                self.error(span, "map aggregate type is not map");
                (None, None)
            }
        };
        for item in items {
            let actual_key_ty = self.validate_operand(scope, &item.key, span);
            let actual_value_ty = self.validate_operand(scope, &item.value, span);
            if let (Some(actual_key_ty), Some(key_ty)) = (actual_key_ty, key_ty) {
                self.require_assignable_or_fitting_constant(
                    &item.key,
                    actual_key_ty,
                    key_ty,
                    span,
                    "map aggregate key type mismatch",
                );
            }
            if let (Some(actual_value_ty), Some(value_ty)) = (actual_value_ty, value_ty) {
                self.require_assignable_or_fitting_constant(
                    &item.value,
                    actual_value_ty,
                    value_ty,
                    span,
                    "map aggregate value type mismatch",
                );
            }
        }
    }

    fn validate_record_aggregate(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        aggregate_ty: MirType,
        items: &[MirNamedOperand],
        span: Span,
    ) {
        let Type::Record(fields) = self.type_kind(aggregate_ty).clone() else {
            self.error(span, "record aggregate type is not record");
            return;
        };
        self.validate_record_aggregate_fields(scope, &fields, items, span);
    }

    fn validate_struct_aggregate(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        def_id: DefId,
        aggregate_ty: MirType,
        items: &[MirNamedOperand],
        span: Span,
    ) {
        self.validate_struct_aggregate_type(def_id, aggregate_ty, span);
        self.validate_named_aggregate_fields(
            scope,
            NamedAggregateTarget::Struct(def_id),
            aggregate_ty,
            items,
            span,
        );
    }

    fn validate_struct_aggregate_type(&mut self, def_id: DefId, aggregate_ty: MirType, span: Span) {
        match self.type_kind(aggregate_ty) {
            Type::Struct(type_def) if *type_def == def_id => {}
            Type::Struct(_) => {
                self.error(span, "struct aggregate DefId does not match aggregate type");
            }
            // A generic struct construction carries its applied type
            // (`Box<N>`); the base must still be this struct.
            Type::Applied(base, _) => {
                if !matches!(
                    self.context.types.get(*base),
                    Type::Struct(type_def) if *type_def == def_id
                ) {
                    self.error(span, "struct aggregate type is not struct");
                }
            }
            _ => self.error(span, "struct aggregate type is not struct"),
        }
    }

    fn validate_named_variant_aggregate(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        def_id: DefId,
        aggregate_ty: MirType,
        items: &[MirNamedOperand],
        span: Span,
    ) {
        self.validate_variant_aggregate_type(def_id, aggregate_ty, span);
        self.validate_named_aggregate_fields(
            scope,
            NamedAggregateTarget::Variant(def_id),
            aggregate_ty,
            items,
            span,
        );
    }

    fn validate_ordered_variant_aggregate(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        def_id: DefId,
        aggregate_ty: MirType,
        items: &[MirAggregateItem],
        span: Span,
    ) {
        self.validate_variant_aggregate_type(def_id, aggregate_ty, span);
        self.validate_ordered_variant_payload(scope, def_id, aggregate_ty, items, span);
    }

    fn validate_variant_aggregate_type(
        &mut self,
        def_id: DefId,
        aggregate_ty: MirType,
        span: Span,
    ) {
        if let Some(enum_def) = self.enum_def_from_type(aggregate_ty) {
            self.validate_variant_parent(def_id, enum_def, span);
        } else {
            self.error(span, "enum variant aggregate type is not enum");
        }
    }

    /// Validate the optional interval stride as a numeric operand, never an element or spread.
    ///
    /// A stride need not match the interval element type. This check appends operand/type
    /// errors but does not prove that a runtime step is nonzero or has the correct direction.
    /// The stride is not compared with a step encoded in the interval's semantic type.
    fn validate_interval_step(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        step: &MirAggregateItem,
        span: Span,
    ) {
        let MirAggregateItem::Operand(step) = step else {
            self.error(span, "interval aggregate step cannot spread");
            return;
        };
        if let Some(step_ty) = self.validate_operand(scope, step, span)
            && !self.is_numeric_type(step_ty)
        {
            self.error(span, "interval aggregate step must be numeric");
        }
    }

    /// Require one positional operand assignable to the shared cell's content type.
    ///
    /// `cell_ty` describes content, not a separate semantic wrapper. The common assignment
    /// helper's integer, character, and policy-float literal exceptions apply. A wrong arity or
    /// spread reports an error and returns before operand checking; this does not analyze
    /// sharing or lifetime safety.
    fn validate_shared_cell_aggregate(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        cell_ty: MirType,
        items: &[MirAggregateItem],
        span: Span,
    ) {
        let [MirAggregateItem::Operand(value)] = items else {
            self.error(span, "shared cell aggregate requires exactly one operand");
            return;
        };
        if let Some(value_ty) = self.validate_operand(scope, value, span) {
            self.require_assignable_or_fitting_constant(
                value,
                value_ty,
                cell_ty,
                span,
                "shared cell content type mismatch",
            );
        }
    }

    /// Check a structural record against the field schema embedded in its semantic type.
    ///
    /// Every field is required exactly once: duplicates, unknown names, missing fields, and
    /// nonassignable operand types append errors at `span`. Empty fields/items are valid
    /// together. Unlike nominal structs, records have no optional-field side table here.
    pub(crate) fn validate_record_aggregate_fields(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        fields: &FxHashMap<Symbol, radix_types::TypeId>,
        items: &[MirNamedOperand],
        span: Span,
    ) {
        let mut seen = FxHashSet::default();
        for item in items {
            let value_ty = self.validate_operand(scope, &item.value, span);
            if !seen.insert(item.name) {
                self.error(span, "record aggregate field is duplicated");
            }
            let Some(expected_ty) = fields.get(&item.name).copied() else {
                self.error(span, "record aggregate references unknown field");
                continue;
            };
            if let Some(value_ty) = value_ty {
                self.require_assignable(
                    value_ty,
                    MirType::semantic(expected_ty),
                    span,
                    "record aggregate field type mismatch",
                );
            }
        }
        for field in fields.keys() {
            if !seen.contains(field) {
                self.error(span, "record aggregate is missing required field");
            }
        }
    }

    /// Check named environment fields against the captures of a program-local environment ID.
    ///
    /// Every capture is required once with an assignable value type. An unknown ID appends an
    /// error and stops this subcheck; otherwise invalid operands, duplicates, unknown names,
    /// type mismatches, and omissions accumulate. Capture source identity is not checked here.
    /// Metadata capture names must be unique: collecting them into a map collapses duplicates.
    /// This check is keyed by environment ID, not by the aggregate's semantic type.
    pub(crate) fn validate_closure_environment_aggregate(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        environment_id: MirClosureEnvironmentId,
        items: &[MirNamedOperand],
        span: Span,
    ) {
        let Some(environment) = self
            .context
            .closure_environments
            .get(&environment_id)
            .cloned()
        else {
            self.error(span, "closure environment aggregate is missing metadata");
            return;
        };
        // Remove matches so that any metadata left over identifies an omitted capture. The
        // separate seen set still detects duplicates after their expected entries are consumed.
        let mut expected = environment
            .captures
            .iter()
            .map(|capture| (capture.name, (capture.source, capture.ty)))
            .collect::<FxHashMap<_, _>>();
        let mut seen = FxHashSet::default();
        for item in items {
            let value_ty = self.validate_operand(scope, &item.value, span);
            if !seen.insert(item.name) {
                self.error(span, "closure environment field is duplicated");
            }
            let Some((_, expected_ty)) = expected.remove(&item.name) else {
                self.error(span, "closure environment references unknown capture");
                continue;
            };
            if let Some(value_ty) = value_ty {
                self.require_assignable(
                    value_ty,
                    expected_ty,
                    span,
                    "closure environment capture type mismatch",
                );
            }
        }
        if !expected.is_empty() {
            self.error(span, "closure environment is missing required capture");
        }
    }

    /// Check a closure's environment identity, target existence, and declared function type.
    ///
    /// Metadata must name the same function and exact `MirType` as the closure value. The
    /// function must exist in `scope`, and the environment operand must be valid; this method
    /// does not compare that operand's type to a capture schema or check the body's signature.
    /// Missing metadata reports an error and stops the check; other failures accumulate.
    pub(crate) fn validate_closure_value(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        closure: &MirClosureValue,
        value_ty: MirType,
        span: Span,
    ) {
        let Some(environment) = self
            .context
            .closure_environments
            .get(&closure.environment_id)
            .cloned()
        else {
            self.error(span, "closure value is missing environment metadata");
            return;
        };
        if environment.function != closure.function {
            self.error(
                span,
                "closure value function does not match environment metadata",
            );
        }
        if environment.value_ty != value_ty {
            self.error(
                span,
                "closure value type does not match environment metadata",
            );
        }
        if !scope.functions_by_id.contains_key(&closure.function) {
            self.error(
                span,
                format!("closure function f{} does not exist", closure.function.0),
            );
        }
        self.validate_operand(scope, &closure.environment, span);
        if !matches!(self.type_kind(value_ty), Type::Func(_)) {
            self.error(span, "closure value result type is not a function");
        }
    }

    /// Check nominal struct or variant fields using a definition-keyed schema.
    ///
    /// `target` selects the schema and enables struct omission/`Nil` allowances from
    /// `optional_struct_fields`; variants require every declared field. `aggregate_ty` supplies
    /// applied generic arguments when the aggregate type is applied. Caller checks nominal
    /// identity/variant parentage. Errors cover invalid operands, duplicate/unknown/missing
    /// fields, absent metadata, and type mismatches, accepting fitting integer literals.
    /// Missing schema metadata still permits operand/duplicate checks before one metadata error.
    /// Optionality permits omission but does not evaluate defaults or populate missing fields.
    fn validate_named_aggregate_fields(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        target: NamedAggregateTarget,
        aggregate_ty: MirType,
        items: &[MirNamedOperand],
        span: Span,
    ) {
        let fields = match target {
            NamedAggregateTarget::Struct(def_id) => self.context.struct_fields.get(&def_id),
            NamedAggregateTarget::Variant(def_id) => self.context.variant_fields.get(&def_id),
        };

        let mut seen = FxHashSet::default();
        for item in items {
            let value_ty = self.validate_operand(scope, &item.value, span);
            if !seen.insert(item.name) {
                self.error(span, "named aggregate field is duplicated");
            }
            let Some(fields) = fields else {
                continue;
            };
            let Some(raw_ty) = fields.get(&item.name).copied() else {
                self.error(span, "named aggregate references unknown field");
                continue;
            };
            let Some(expected_ty) =
                self.instantiate_named_field_ty(target, aggregate_ty, item.name, raw_ty, span)
            else {
                continue;
            };
            // Omission is represented either by no field or an explicit nil placeholder.
            // Consult construction optionality, not just the field's semantic nullability.
            if matches!(item.value, MirOperand::Constant(MirConstant::Nil))
                && self.is_optional_struct_field(target, item.name)
            {
                continue;
            }
            if let Some(value_ty) = value_ty {
                self.require_assignable_or_fitting_constant(
                    &item.value,
                    value_ty,
                    expected_ty,
                    span,
                    "named aggregate field type mismatch",
                );
            }
        }

        let Some(fields) = fields else {
            self.error(span, "named aggregate is missing field metadata");
            return;
        };
        let mut missing: Vec<Symbol> = fields
            .keys()
            .copied()
            .filter(|field| !seen.contains(field) && !self.is_optional_struct_field(target, *field))
            .collect();
        if missing.is_empty() {
            return;
        }
        let field_order = match target {
            NamedAggregateTarget::Struct(def_id) => self.context.struct_field_order.get(&def_id),
            NamedAggregateTarget::Variant(def_id) => self.context.variant_field_order.get(&def_id),
        };
        missing.sort_by_key(|field| {
            let pos = field_order
                .and_then(|order| order.iter().position(|ordered| ordered == field))
                .unwrap_or(usize::MAX);
            (pos, field.0)
        });
        let owner = self.format_named_aggregate_target(target);
        let message = if let [only] = missing.as_slice() {
            format!(
                "{owner} is missing required field {}",
                self.format_field_name(*only)
            )
        } else {
            let names = missing
                .iter()
                .map(|field| self.format_field_name(*field))
                .collect::<Vec<_>>()
                .join(", ");
            format!("{owner} is missing required fields: {names}")
        };
        self.errors.push(MirValidationError::with_issue(
            span,
            NAMED_AGGREGATE_MISSING_REQUIRED_FIELD,
            message,
        ));
    }

    fn format_named_aggregate_target(&self, target: NamedAggregateTarget) -> String {
        let (kind, def_id) = match target {
            NamedAggregateTarget::Struct(def_id) => ("struct", def_id),
            NamedAggregateTarget::Variant(def_id) => ("variant", def_id),
        };
        match self.context.display_names.get(&def_id) {
            Some(name) if !name.is_empty() => format!("{kind} `{name}`"),
            _ => format!("{kind} def#{}", def_id.0),
        }
    }

    fn format_field_name(&self, field: Symbol) -> String {
        self.context
            .interner
            .as_interner()
            .and_then(|interner| interner.strings().get(field.0 as usize))
            .map_or_else(|| format!("field#{}", field.0), |name| format!("`{name}`"))
    }

    fn instantiate_named_field_ty(
        &mut self,
        target: NamedAggregateTarget,
        aggregate_ty: MirType,
        field_name: Symbol,
        raw_ty: MirType,
        span: Span,
    ) -> Option<MirType> {
        // A generic construction's field types must instantiate at the
        // aggregate's applied arguments; the raw metadata still carries
        // the declaration's size params.
        if !matches!(self.type_kind(aggregate_ty), Type::Applied(..)) {
            return Some(raw_ty);
        }
        match target {
            NamedAggregateTarget::Struct(_) => self.project_field(aggregate_ty, field_name, span),
            NamedAggregateTarget::Variant(_) => {
                self.instantiate_variant_field_ty(aggregate_ty, raw_ty, span)
            }
        }
    }

    fn is_optional_struct_field(&self, target: NamedAggregateTarget, field_name: Symbol) -> bool {
        let NamedAggregateTarget::Struct(def_id) = target else {
            return false;
        };
        self.context
            .optional_struct_fields
            .get(&def_id)
            .is_some_and(|optional| optional.contains(&field_name))
    }

    /// Check positional variant payload arity/types against declaration-order field metadata.
    ///
    /// The caller validates parentage. Applied enum types substitute payload parameters, and
    /// fitting integer literals are accepted. Spreads are always refused. If `variant_fields`
    /// has no entry, only operands/spreads are checked: this path does not report missing
    /// metadata or establish payload arity. An explicit empty schema instead requires no items.
    fn validate_ordered_variant_payload(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        def_id: DefId,
        aggregate_ty: MirType,
        items: &[MirAggregateItem],
        span: Span,
    ) {
        let Some(fields) = self.context.variant_fields.get(&def_id).cloned() else {
            // No declared payload metadata to check against; still validate
            // every operand (and reject a positional spread).
            self.validate_untyped_variant_payload(scope, items, span);
            return;
        };
        let Some(field_tys) = self.variant_payload_field_tys(def_id, &fields, span) else {
            return;
        };
        if items.len() != field_tys.len() {
            self.error(
                span,
                format!(
                    "enum variant aggregate element count {} does not match variant payload arity {}",
                    items.len(),
                    field_tys.len()
                ),
            );
        }
        for (i, item) in items.iter().enumerate() {
            let (value, is_spread) = unpack_aggregate_item(item);
            let value_ty = self.validate_operand(scope, value, span);
            if is_spread {
                self.error(span, "enum variant aggregate spread is unsupported");
                continue;
            }
            let Some(raw_field_ty) = field_tys.get(i).copied() else {
                continue;
            };
            // A generic construction's payload field types instantiate at the
            // aggregate's applied arguments, as in the named-variant path.
            let Some(expected_ty) =
                self.instantiate_variant_field_ty(aggregate_ty, raw_field_ty, span)
            else {
                continue;
            };
            if let Some(value_ty) = value_ty {
                self.require_assignable_or_fitting_constant(
                    value,
                    value_ty,
                    expected_ty,
                    span,
                    "enum variant aggregate element type mismatch",
                );
            }
        }
    }

    fn validate_untyped_variant_payload(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        items: &[MirAggregateItem],
        span: Span,
    ) {
        for item in items {
            let (value, is_spread) = unpack_aggregate_item(item);
            self.validate_operand(scope, value, span);
            if is_spread {
                self.error(span, "enum variant aggregate spread is unsupported");
            }
        }
    }

    /// Recover raw payload types in declaration order, or numeric-symbol order as a fallback.
    ///
    /// `variant_field_order` is authoritative when present; a listed name absent from `fields`
    /// appends an error and returns `None`. The producer must list every field exactly once:
    /// completeness and duplicate names are not checked here. An absent order uses the same
    /// symbol ordering as enum representation selection; an empty order yields an empty vector.
    fn variant_payload_field_tys(
        &mut self,
        def_id: DefId,
        fields: &FxHashMap<Symbol, MirType>,
        span: Span,
    ) -> Option<Vec<MirType>> {
        if let Some(order) = self.context.variant_field_order.get(&def_id).cloned() {
            let mut field_tys = Vec::with_capacity(order.len());
            for name in &order {
                if let Some(field_ty) = fields.get(name).copied() {
                    field_tys.push(field_ty);
                } else {
                    self.error(
                        span,
                        "enum variant aggregate payload metadata is missing a declared field",
                    );
                    return None;
                }
            }
            return Some(field_tys);
        }
        let mut entries = fields.iter().collect::<Vec<_>>();
        entries.sort_by_key(|(name, _)| name.0);
        Some(entries.into_iter().map(|(_, ty)| *ty).collect())
    }

    /// Substitute a raw variant field type using a direct applied enum's type arguments.
    ///
    /// Non-applied types, non-enum bases, or absent parameter metadata return `raw_field_ty`
    /// unchanged. Arity mismatch and existing-type instantiation failures append errors and
    /// return `None`; any size argument also returns `None`, but without a diagnostic here.
    /// Successful substitution reuses an already-interned type and returns semantic identity
    /// only, discarding the raw field's layout annotation. The arena is never extended.
    /// Shape bindings are empty: this helper does not resolve enum size parameters.
    pub(crate) fn instantiate_variant_field_ty(
        &mut self,
        aggregate_ty: MirType,
        raw_field_ty: MirType,
        span: Span,
    ) -> Option<MirType> {
        let Type::Applied(base, args) = self.type_kind(aggregate_ty) else {
            return Some(raw_field_ty);
        };
        let (base, args) = (*base, args.clone());
        let Type::Enum(enum_def) = self.context.types.get(base) else {
            return Some(raw_field_ty);
        };
        let Some(params) = self.context.enum_type_params.get(enum_def) else {
            return Some(raw_field_ty);
        };
        if params.len() != args.len() {
            self.error(
                span,
                "applied enum variant aggregate type argument count mismatch",
            );
            return None;
        }
        let type_args = args
            .into_iter()
            .map(|arg| match arg {
                radix_types::AppliedArg::Type(id) => Some(id),
                radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => None,
            })
            .collect::<Option<Vec<_>>>()?;
        let bindings = params
            .iter()
            .copied()
            .zip(type_args.into_iter().map(MirType::semantic))
            .collect::<MirGenericBindings>();
        self.instantiate_existing(
            raw_field_ty,
            &bindings,
            &MirShapeBindings::default(),
            &MirPolicyBindings::default(),
            span,
        )
        .map_err(|error| self.error(error.span, error.message))
        .ok()
    }

    /// Recognize tensor destination mismatches delegated to an expression-origin store check.
    ///
    /// `expected_ty` is the instantiated result; `destination_ty` is the receiving place. Only
    /// destination `Runtime(ExpressionAxis)` dimensions may differ, with equal element type,
    /// rank, and every other dimension. At least one dimension must differ to return `true`.
    /// This recognizes the type marker; it does not locate or prove a runtime check instruction.
    fn destination_defers_to_store_shape_check(
        &self,
        expected_ty: MirType,
        destination_ty: MirType,
    ) -> bool {
        let types = self.context.types.as_table();
        let (Some((element, expected_dims)), Some((destination_element, destination_dims))) = (
            super::value::tensor_type_dims(types, expected_ty.semantic_id()),
            super::value::tensor_type_dims(types, destination_ty.semantic_id()),
        ) else {
            return false;
        };
        if !types.equals(element, destination_element)
            || expected_dims.len() != destination_dims.len()
        {
            return false;
        }
        let mut deferred = false;
        for (expected_dim, destination_dim) in expected_dims.iter().zip(&destination_dims) {
            if types.index_equals(*expected_dim, *destination_dim) {
                continue;
            }
            if !matches!(
                types.get_index(*destination_dim),
                IndexExpr::Runtime(RuntimeExtentId::ExpressionAxis { .. })
            ) {
                return false;
            }
            deferred = true;
        }
        deferred
    }

    /// Validate an optional result destination with fresh, call-local shape bindings.
    ///
    /// Generic bindings are extended in place; inferred shapes are discarded after this call.
    /// Use the shape-aware helper when argument-derived size witnesses must constrain the result.
    /// `None` for `expected_ty` means no result contract is known, not necessarily a void result.
    /// See `validate_optional_destination_with_shapes` for destination omission and error rules.
    pub(crate) fn validate_optional_destination(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        destination: Option<&MirPlace>,
        expected_ty: Option<MirType>,
        span: Span,
        generic_bindings: &mut GenericTypeBindings,
    ) {
        let mut shape_bindings = MirShapeBindings::default();
        let mut policy_bindings = MirPolicyBindings::default();
        self.validate_optional_destination_with_shapes(
            scope,
            destination,
            expected_ty,
            span,
            generic_bindings,
            &mut shape_bindings,
            &mut policy_bindings,
        );
    }

    /// Validate a call result's place and type while retaining generic and shape witnesses.
    ///
    /// Both binding maps are caller-owned and may already contain argument-derived facts;
    /// result inference must agree with them before assignability is checked. A known result
    /// with no destination is accepted only for the canonical vacuum/never semantic IDs, not
    /// aliases or other unit-like types. A destination with no known result type is checked as
    /// a place only; two `None`s need no check. Type/place failures append errors, and binding
    /// updates are not rolled back. Expression-origin tensor axes may defer equality to the
    /// store boundary; this method does not check that a guarding instruction exists.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn validate_optional_destination_with_shapes(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        destination: Option<&MirPlace>,
        expected_ty: Option<MirType>,
        span: Span,
        generic_bindings: &mut GenericTypeBindings,
        shape_bindings: &mut MirShapeBindings,
        policy_bindings: &mut MirPolicyBindings,
    ) {
        match (destination, expected_ty) {
            (Some(destination), Some(expected_ty)) => {
                if let Some(destination_ty) = self.validate_place(scope, destination, span) {
                    // A result place can supply generic witnesses not determined by arguments;
                    // bind it before instantiating the expected result, sharing argument facts.
                    self.bind_generic_type_witness(
                        expected_ty,
                        destination_ty,
                        generic_bindings,
                        shape_bindings,
                        policy_bindings,
                        span,
                        "destination type mismatch",
                    );
                    if let Some(expected_ty) = self.instantiate_generic_type(
                        expected_ty,
                        generic_bindings,
                        shape_bindings,
                        policy_bindings,
                        span,
                    ) && !self
                        .destination_defers_to_store_shape_check(expected_ty, destination_ty)
                    {
                        self.require_assignable(
                            expected_ty,
                            destination_ty,
                            span,
                            "destination type mismatch",
                        );
                    }
                }
            }
            (Some(destination), None) => {
                self.validate_place(scope, destination, span);
            }
            (None, Some(expected_ty)) => {
                if !self.is_vacuum(expected_ty) && !self.is_numquam(expected_ty) {
                    self.error(span, "non-vacuum result has no destination");
                }
            }
            (None, None) => {}
        }
    }
}
