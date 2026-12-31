//! Aggregate values and scalar ascription from analyzed HIR to MIR operands.
//!
//! Owns literal construction, interval construction/clamping, object-to-aggregate
//! `verte`, struct defaults and copy-with-changes, and embedded JSON values.
//! `expr.rs` dispatches expressions here; `runtime.rs` owns runtime conversions
//! and `lower.rs` supplies storage allocation, variant payloads, and type zeros.
//!
//! Expression types, definition IDs, and field symbols must belong to the
//! builder's type table, interner, and context maps. Local struct declarations,
//! imported defaults, field-type maps, variant metadata, and `creo` hooks supply
//! facts that cannot be recovered from literal syntax. Field completeness and
//! duplicate-name legality are not rechecked here: analyzed HIR must establish
//! them, and final MIR validation checks the constructed representation. Helpers
//! that emit statements require an open builder frontier. Alias peeling is local
//! to each helper, not a general normalization step for all constructors.
//!
//! Constructors write fresh temps with ordered, named, or keyed fields; scalar
//! JSON leaves instead remain constants. Child expressions are lowered in the
//! order specified by each helper. Calls and diagnostics accumulate in the
//! builder, with no file I/O or process execution. `None` means no operand was
//! produced, including child failure or control transfer; mutations are not
//! rolled back. `Some` is not a validation proof: sealed-frontier errors and
//! recovered variant payloads can leave diagnostics alongside an operand.
//! Whole-program assembly rejects those diagnostics and validates MIR in
//! `lower.rs`; aggregate checks live in `radix-mir/src/validate/aggregate.rs`.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for lowering
use super::*;

/// Policy for filling struct fields omitted from an explicit literal/object list.
///
/// Explicit values always win. This policy only selects how metadata supplies
/// the remaining fields; it does not check that every required field is present.
pub(super) enum StructFieldFill {
    /// Select construction defaults for local declarations or imported initializer metadata.
    ///
    /// Local fields prefer `init` expressions, then nil for `sponte`. Imported
    /// fields use only the carried defaults; absent required fields stay absent.
    Construction,
    /// Fill omitted known fields with their type zero, ignoring `init` and `sponte`.
    ///
    /// With no local declaration, use the imported field-type map. Neither policy
    /// synthesizes a field for which no metadata is available.
    AllZero,
}

/// Named aggregates whose fields have already been lowered.
pub(in crate::lower) enum NamedAggregateKind {
    Record,
    Struct(DefId),
}

impl FunctionBuilder<'_> {
    /// Construct an interval with ordered start, end, and optional step operands.
    ///
    /// Bounds are lowered start first, then end, then step. `None` for `step`
    /// omits the third field rather than synthesizing a unit stride. `kind`
    /// controls inclusivity, not bound ordering or stride validation. The result
    /// temp keeps `expr`'s analyzed interval type and span.
    ///
    /// # Errors
    ///
    /// Returns `None` if a child fails to lower or `expr` lacks its analyzed type.
    /// Stride checks belong to the consumer of the interval, not this constructor.
    pub(super) fn lower_interval_expr(
        &mut self,
        start: &HirExpression,
        end: &HirExpression,
        step: Option<&HirExpression>,
        kind: HirRangeKind,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        // A step is a positive stride over a window (`xs[a‥b per n]`): it rides
        // as an optional third operand, checked positive where the window is
        // read.
        let mut fields = vec![
            MirAggregateItem::Operand(self.lower_expr_value(start)?),
            MirAggregateItem::Operand(self.lower_expr_value(end)?),
        ];
        if let Some(step) = step {
            fields.push(MirAggregateItem::Operand(self.lower_expr_value(step)?));
        }
        let ty = self.expr_ty(expr)?;
        Some(self.construct_temp(
            MirAggregateKind::Interval { inclusive: matches!(kind, HirRangeKind::Inclusive) },
            MirAggregateFields::Ordered(fields),
            ty,
            expr.span,
        ))
    }

    /// Emit interval intersection/clamping through the collection runtime intrinsic.
    ///
    /// With no recovery, lowers source before target and uses `expr`'s type.
    /// The intrinsic owns the clamp operation: this helper does not inspect
    /// either interval's bounds or decide whether their intersection is empty.
    ///
    /// # Errors
    ///
    /// Construct the empty representation selected by `vacua`'s analyzed type.
    ///
    /// Array/queue/stack families share array storage; maps/ledgers, sets,
    /// tensors, and sparse tensors select their own kinds. Empty fields denote
    /// an empty value, not missing initialization. Aliases are peeled for kind
    /// selection, but the temp retains the original analyzed type. No contextual
    /// type, tensor shape, or element value is inferred here.
    ///
    /// # Errors
    ///
    /// Returns `None` with a diagnostic for a missing or non-collection type.
    pub(super) fn lower_vacua(&mut self, expr: &HirExpression) -> Option<MirOperand> {
        let Some(type_id) = expr.ty else {
            self.errors
                .push(MirError::missing_type(expr.span, "vacua expression"));
            return None;
        };
        let ty = MirType::semantic(type_id);
        match self.normalized_type(type_id) {
            Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::RangedArray { .. }
            | Type::Queue(_)
            | Type::BoundedQueue { .. }
            | Type::Stack(_)
            | Type::BoundedStack { .. }
            | Type::Heap { .. } => Some(self.construct_temp(
                MirAggregateKind::Array,
                MirAggregateFields::Ordered(Vec::new()),
                ty,
                expr.span,
            )),
            Type::Map(_, _) | Type::Ledger(_, _) => {
                Some(self.construct_temp(MirAggregateKind::Map, MirAggregateFields::Keyed(Vec::new()), ty, expr.span))
            }
            Type::Set(_) => {
                Some(self.construct_temp(MirAggregateKind::Set, MirAggregateFields::Ordered(Vec::new()), ty, expr.span))
            }
            Type::Tensor(_, _) => Some(self.construct_temp(
                MirAggregateKind::Tensor,
                MirAggregateFields::Ordered(Vec::new()),
                ty,
                expr.span,
            )),
            Type::Sparse(_, _) => Some(self.construct_temp(
                MirAggregateKind::SparseTensor,
                MirAggregateFields::Ordered(Vec::new()),
                ty,
                expr.span,
            )),
            _ => {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "vacua without collection type before aggregate MIR lowering",
                ));
                None
            }
        }
    }

    /// Whether a `conversio` `⊥` fallback must be lowered into a failure-only block
    /// rather than eagerly in the main block.
    ///
    /// Defers call-containing expressions (side-effect order) and pure, nullary
    /// container constructions (`empty`, empty `[]` / `{}`) whose type uses heap
    /// allocation, so happy-path extractions avoid throwaway container allocations.
    pub(super) fn should_defer_conversio_recovery(&self, recovery: &HirExpression) -> bool {
        if radix_hir::visit::expr_contains_call(recovery) {
            return true;
        }
        expr_is_pure_nullary_construction(recovery)
            && !recovery.ty.is_some_and(|id| {
                matches!(
                    self.normalized_type(id),
                    Type::Tensor(..)
                        | Type::Vector(..)
                        | Type::Matrix(..)
                        | Type::Struct(_)
                        | Type::Record(_)
                        | Type::Applied(..)
                )
            })
    }
}

fn expr_is_pure_nullary_construction(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Empty => true,
        HirExpressionKind::Array(elements) => elements.is_empty(),
        HirExpressionKind::Literal(HirLiteral::JsonValue(radix_syntax::JsonValue::Object(members))) => {
            members.is_empty()
        }
        HirExpressionKind::Literal(HirLiteral::JsonValue(radix_syntax::JsonValue::Array(items))) => items.is_empty(),
        HirExpressionKind::Ascribe { source, entries, .. } => {
            entries.as_ref().is_some_and(Vec::is_empty)
                || (entries.is_none() && expr_is_pure_nullary_construction(source))
        }
        _ => false,
    }
}

impl FunctionBuilder<'_> {
    /// Lower a tuple literal into an ordered MIR aggregate temp.
    ///
    /// Elements are evaluated in order. Numeric literals for sized member
    /// slots are materialized through typed temps: a bare `Int` constant has
    /// the default integer type at validation, not its destination's width.
    /// Tuple arity and member compatibility remain analysis/validation duties.
    ///
    /// # Errors
    ///
    /// Returns `None` for missing expression types or child-lowering failures.
    pub(super) fn lower_tuple(&mut self, items: &[HirExpression], expr: &HirExpression) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        let member_tys: Vec<TypeId> = match self.normalized_type(ty.semantic_id()) {
            Type::Tuple(elements) => elements.clone(),
            _ => Vec::new(),
        };
        let mut fields = Vec::with_capacity(items.len());
        for (index, item) in items.iter().enumerate() {
            let value = self.lower_expr_value(item)?;
            let value = match member_tys.get(index).copied() {
                Some(member_ty) if is_numeric_literal(item) && self.takes_sized_member_type(member_ty) => {
                    self.assign_temp(MirValueKind::Operand(value), MirType::semantic(member_ty), item.span)
                }
                _ => value,
            };
            fields.push(MirAggregateItem::Operand(value));
        }
        Some(self.construct_temp(MirAggregateKind::Tuple, MirAggregateFields::Ordered(fields), ty, expr.span))
    }

    /// Lower an array-like literal into the requested aggregate kind.
    ///
    /// The same ordered-field path is used for arrays and set casts from array
    /// syntax; the caller decides which MIR aggregate kind the target type
    /// requires. Spreads remain spread operands rather than being expanded here.
    /// An empty input constructs an empty value.
    ///
    /// # Errors
    ///
    /// Returns `None` for child failures, unresolved shape holes, or a missing
    /// expression type. `construct_ordered` selects the collection carrier when
    /// the analyzed destination type is optional or a union.
    pub(super) fn lower_array(
        &mut self,
        elements: &[HirArrayElement],
        expr: &HirExpression,
        kind: MirAggregateKind,
    ) -> Option<MirOperand> {
        let fields = self.lower_array_items(elements)?;
        self.construct_ordered(kind, fields, expr)
    }

    /// Build the list a folded imported list constant stands for, from its
    /// already lowered element operands.
    ///
    /// Operands must be valid in the current function and available at this
    /// construction point. Their order is retained; empty means an empty array.
    ///
    /// # Errors
    ///
    /// Returns `None` with a diagnostic if `expr` has no analyzed type. This
    /// helper does not coerce or typecheck the supplied operands; the enclosing
    /// builder must still pass whole-program MIR validation.
    pub(super) fn construct_array_from_operands(
        &mut self,
        operands: Vec<MirOperand>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let fields = operands
            .into_iter()
            .map(MirAggregateItem::Operand)
            .collect();
        self.construct_ordered(MirAggregateKind::Array, fields, expr)
    }

    /// Widen `array<RangedInt>` / `array<WitnessRangedInt>` to `array<Numerus>` when any
    /// lowered element operand was unwrapped to its plain integer carrier (such as an `apud`
    /// coordinate binder in MIR locals/params).
    pub(super) fn widen_ranged_array_for_operands(&self, array_ty: TypeId, items: &[MirAggregateItem]) -> TypeId {
        let (elem_ty, bounded_cap) = match self.normalized_type(array_ty) {
            Type::Array(elem_ty) | Type::RangedArray { element: elem_ty, .. } => (*elem_ty, None),
            Type::BoundedArray { element: elem_ty, capacity } => (*elem_ty, Some(*capacity)),
            _ => return array_ty,
        };
        let unwrapped = self.unwrap_ranged_int_carrier(elem_ty);
        if unwrapped != elem_ty
            && items.iter().any(|item| match item {
                MirAggregateItem::Operand(op) => self
                    .operand_carrier_ty(op)
                    .is_some_and(|op_ty| !self.types.is_assignable(op_ty.semantic_id(), elem_ty)),
                MirAggregateItem::Spread(_) => false,
            })
        {
            if let Some(capacity) = bounded_cap
                && let Some(widened) = self
                    .types
                    .find_equal(&Type::BoundedArray { element: unwrapped, capacity })
            {
                return widened;
            }
            if let Some(widened) = self.types.find_array(unwrapped) {
                return widened;
            }
        }
        array_ty
    }

    /// Construct using the collection carrier inside a contextual optional/union.
    ///
    /// Leaving the aggregate typed as the whole destination would make an array
    /// construction claim to construct an option or union. The surrounding store
    /// owns widening; a non-unique carrier is left unchanged for later validation.
    fn construct_ordered(
        &mut self,
        kind: MirAggregateKind,
        fields: Vec<MirAggregateItem>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        let mut carrier = self.ordered_literal_carrier(ty.semantic_id());
        if kind == MirAggregateKind::Array {
            carrier = self.widen_ranged_array_for_operands(carrier, &fields);
        }
        let ty = MirType::semantic(carrier);
        Some(self.construct_temp(kind, MirAggregateFields::Ordered(fields), ty, expr.span))
    }

    /// Find the unique ordered collection carrier inside an option or union.
    ///
    /// A literal may carry its destination's contextual type rather than the
    /// collection type it constructs. Recurse through option/union members and
    /// peel aliases for classification, leaving widening to the surrounding
    /// store. Return the input ID unchanged when no unique ordered member is
    /// found, without diagnosing ambiguity or inventing a type. Repeated matching
    /// members count as multiple candidates; this is not union canonicalization.
    fn ordered_literal_carrier(&self, ty: TypeId) -> TypeId {
        let is_ordered = |ty: TypeId| {
            matches!(
                self.normalized_type(ty),
                Type::Array(_)
                    | Type::BoundedArray { .. }
                    | Type::RangedArray { .. }
                    | Type::Queue(_)
                    | Type::BoundedQueue { .. }
                    | Type::Stack(_)
                    | Type::BoundedStack { .. }
                    | Type::Set(_)
                    | Type::Vector(_, _)
            )
        };
        let members: Vec<TypeId> = match self.normalized_type(ty) {
            Type::Option(inner) => vec![*inner],
            Type::Union(members) => members.clone(),
            _ => return ty,
        };
        let mut ordered = members
            .into_iter()
            .map(|member| self.ordered_literal_carrier(member))
            .filter(|member| is_ordered(*member));
        match (ordered.next(), ordered.next()) {
            (Some(only), None) => only,
            _ => ty,
        }
    }

    /// Lower elements in written order without flattening spreads.
    ///
    /// An inference hole is an upstream shape fact still unresolved, not an empty
    /// slot: diagnose it and return `None` rather than dropping an element.
    fn lower_array_items(&mut self, elements: &[HirArrayElement]) -> Option<Vec<MirAggregateItem>> {
        let mut fields = Vec::with_capacity(elements.len());
        for element in elements {
            match element {
                HirArrayElement::Expr(expr) => {
                    fields.push(MirAggregateItem::Operand(self.lower_expr_value(expr)?));
                }
                HirArrayElement::Spread(expr) => {
                    fields.push(MirAggregateItem::Spread(self.lower_expr_value(expr)?));
                }
                HirArrayElement::Infer(span) => {
                    self.errors.push(MirError::unsupported(
                        *span,
                        "unresolved shape inference hole before MIR lowering",
                    ));
                    return None;
                }
            }
        }
        Some(fields)
    }

    /// Construct a known struct, merge omitted fields, then invoke its `creo` hook.
    ///
    /// `def_id`, symbols, and `expr`'s type must describe the same analyzed
    /// struct in the builder's context. Explicit fields evaluate in input order
    /// before defaults. The returned operand names the fresh constructed temp.
    ///
    /// # Errors
    ///
    /// Returns `None` for failed field/default lowering or a missing result type;
    /// completeness is left to analysis and final aggregate validation.
    pub(super) fn lower_struct_literal(
        &mut self,
        def_id: DefId,
        fields: &[(radix_lexer::Symbol, HirExpression)],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        let explicit: Vec<_> = fields.iter().map(|(name, value)| (*name, value)).collect();
        let named =
            self.materialize_struct_fields(def_id, Some(ty), &explicit, &StructFieldFill::Construction, expr.span)?;
        Some(self.construct_named_aggregate(NamedAggregateKind::Struct(def_id), named, ty, expr.span))
    }

    /// Construct from already lowered named operands, retaining struct construction hooks.
    pub(in crate::lower) fn construct_named_aggregate(
        &mut self,
        kind: NamedAggregateKind,
        fields: Vec<MirNamedOperand>,
        ty: MirType,
        span: Span,
    ) -> MirOperand {
        let (aggregate, hook) = match kind {
            NamedAggregateKind::Record => (MirAggregateKind::Record, None),
            NamedAggregateKind::Struct(def) => (MirAggregateKind::Struct(def), Some(def)),
        };
        let result = self.construct_temp(aggregate, MirAggregateFields::Named(fields), ty, span);
        if let Some(def) = hook {
            self.call_creo_hook(def, &result, span);
        }
        result
    }

    /// Run the genus's `creo` post-construction hook on a freshly constructed
    /// aggregate, after field defaults and overrides are merged. A genus
    /// without a `creo` method constructs unchanged. The context map selects
    /// the definition; this emits a destination-less call and does not check
    /// the hook's signature or alternate-exit behavior locally.
    pub(super) fn call_creo_hook(&mut self, def_id: DefId, constructed: &MirOperand, span: Span) {
        let Some(hook) = self
            .context
            .frozen
            .dispatch
            .creo_hooks
            .get(&def_id)
            .copied()
        else {
            return;
        };
        self.append_stmt(MirStatement {
            kind: MirStatementKind::Call {
                destination: None,
                callee: MirCallee::definition_with_type_args(hook, Vec::new()),
                args: vec![constructed.clone()],
            },
            span,
        });
    }

    /// Lower `verte` construction or scalar ascription to `target`.
    ///
    /// `target` is an analyzed type in this builder's arena. `entries: Some`
    /// supplies object syntax (even when empty); `None` uses `source` syntax.
    /// Structs/records require entries; maps also accept literal JSON objects;
    /// arrays/vectors/sets require array syntax; enums require a direct path to
    /// a known variant call. Applied struct targets retain their arguments.
    /// Dispatch peels target aliases before selecting the constructor shape.
    /// Existing values of the same collection type also permit identity ascription.
    ///
    /// Object construction lowers entry values instead of evaluating `source`
    /// as a separate expression. Enum construction similarly uses the resolved
    /// variant ID and arguments, not a runtime evaluation of the callee path.
    /// Target identity must agree with `expr.ty`: records use the expression's
    /// type, while maps, sequences, and enums construct at `target`.
    ///
    /// Other targets without entries lower the source and materialize it at
    /// the target type, except `bivalens` to primitive/sized `numerus`, which
    /// emits a conversion. This is not the runtime conversion dispatcher in `runtime.rs`.
    ///
    /// # Errors
    ///
    /// Returns `None` for unsupported target/source shapes, absent required
    /// entries, failed child lowering, or required missing type facts. Variant
    /// payload recovery may return `Some` while recording an error; callers
    /// must still reject the builder's diagnostics before accepting MIR.
    pub fn lower_verte(
        &mut self,
        source: &HirExpression,
        target: TypeId,
        entries: Option<&Vec<HirObjectField>>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let mut target = target;
        while let Type::Alias(_, inner) = self.types.get(target) {
            target = *inner;
        }
        if entries.is_none()
            && matches!(self.types.get(target), Type::Heap { .. })
            && matches!(&source.kind, HirExpressionKind::Empty)
        {
            return self.lower_vacua(source);
        }
        // An explicitly parameterised constructor (`Cista<int> { … }`) carries
        // the applied type as the cast target: construct the struct at that
        // applied type, as the inferred form does.
        let applied_struct = match self.types.get(target) {
            Type::Applied(base, _) => match self.types.get(*base) {
                Type::Struct(def_id) => Some(*def_id),
                _ => None,
            },
            _ => None,
        };
        if let Some(def_id) = applied_struct {
            return self.lower_verte_struct(def_id, source, target, entries, expr);
        }
        // Typed matrix zeros arrive as `verte` over nested rows, not a runtime conversion.
        // Preserve the register aggregate here, as the explicit conversion path does.
        if let Type::Matrix(_, shape) = self.normalized_type(target)
            && let Some((rows, columns)) = radix_semantic_core::literal_matrix_shape(*shape, self.types)
            && let HirExpressionKind::Array(elements) = &source.kind
        {
            return self.lower_matrix_from_nested_lista(elements, rows, columns, MirType::semantic(target), expr);
        }
        // Existing collection values are identity ascriptions, not literals to
        // reconstruct. Keep literal handling below for contextual element types.
        if entries.is_none()
            && matches!(
                self.types.get(target),
                Type::Array(_) | Type::Vector(_, _) | Type::Set(_) | Type::Map(_, _) | Type::Ledger(_, _)
            )
            && !matches!(
                &source.kind,
                HirExpressionKind::Array(_)
                    | HirExpressionKind::Literal(HirLiteral::JsonValue(radix_syntax::JsonValue::Object(_)))
            )
            && source.ty.is_some_and(|ty| self.types.equals(ty, target))
        {
            let operand = self.lower_expr_value(source)?;
            return Some(self.assign_temp(MirValueKind::Operand(operand), MirType::semantic(target), expr.span));
        }
        match self.types.get(target) {
            Type::Struct(def_id) => {
                let def_id = *def_id;
                // A struct value already of the target type (`Plain { n = 5 } ∷ Plain`) has no
                // entries of its own to construct from: it is the value.
                if entries.is_none() && source.ty == Some(target) {
                    return self.lower_expr_value(source);
                }
                self.lower_verte_struct(def_id, source, target, entries, expr)
            }
            Type::Record(field_tys) => {
                let field_tys = field_tys.clone();
                if entries.is_none()
                    && source.ty.is_some_and(|mut ty| {
                        while let Type::Alias(_, inner) = self.types.get(ty) {
                            ty = *inner;
                        }
                        ty == target
                    })
                {
                    return self.lower_expr_value(source);
                }
                let Some(entries) = entries else {
                    self.errors.push(MirError::unsupported(
                        expr.span,
                        "record construction without object entries before aggregate MIR lowering",
                    ));
                    return None;
                };
                let fields = self.lower_record_object_fields(entries, &field_tys, expr.span)?;
                // `entries` retain source order; the target record contributes
                // only the solved field carrier for each named value.
                let ty = self.expr_ty(expr)?;
                Some(self.construct_named_aggregate(NamedAggregateKind::Record, fields, ty, expr.span))
            }
            Type::Complex(component) => {
                let component = *component;
                self.lower_verte_complex(source, target, component, entries, expr)
            }
            Type::Map(_, _) | Type::Ledger(_, _) => {
                // A bare `{ "k": v }` literal ascribed with `∷` stays a JSON
                // value literal source (it has no object entries); its members
                // are the key/value pairs of the ascribed map type, exactly as
                // the declaration form lowers them.
                let fields = match (entries, &source.kind) {
                    (Some(entries), _) => self.lower_map_object_fields(entries, expr.span)?,
                    (
                        None,
                        HirExpressionKind::Literal(HirLiteral::JsonValue(radix_syntax::JsonValue::Object(members))),
                    ) => self.lower_json_map_members(members, expr.span)?,
                    (None, _) => {
                        self.errors.push(MirError::unsupported(
                            expr.span,
                            "map construction without object entries before aggregate MIR lowering",
                        ));
                        return None;
                    }
                };
                let ty = MirType::semantic(target);
                Some(self.construct_temp(MirAggregateKind::Map, MirAggregateFields::Keyed(fields), ty, expr.span))
            }
            Type::Array(_) => {
                let HirExpressionKind::Array(elements) = &source.kind else {
                    self.errors.push(MirError::unsupported(
                        expr.span,
                        "array construction from non-array source before aggregate MIR lowering",
                    ));
                    return None;
                };
                let fields = self.lower_array_items(elements)?;
                let ty = MirType::semantic(target);
                Some(self.construct_temp(MirAggregateKind::Array, MirAggregateFields::Ordered(fields), ty, expr.span))
            }
            Type::Vector(_, _) => {
                let HirExpressionKind::Array(elements) = &source.kind else {
                    self.errors.push(MirError::unsupported(
                        expr.span,
                        "vector construction from non-array source before aggregate MIR lowering",
                    ));
                    return None;
                };
                let fields = self.lower_array_items(elements)?;
                let ty = MirType::semantic(target);
                Some(self.construct_temp(MirAggregateKind::Vector, MirAggregateFields::Ordered(fields), ty, expr.span))
            }
            Type::Set(_) => {
                let HirExpressionKind::Array(elements) = &source.kind else {
                    self.errors.push(MirError::unsupported(
                        expr.span,
                        "set construction from non-array source before aggregate MIR lowering",
                    ));
                    return None;
                };
                let fields = self.lower_array_items(elements)?;
                let ty = MirType::semantic(target);
                Some(self.construct_temp(MirAggregateKind::Set, MirAggregateFields::Ordered(fields), ty, expr.span))
            }
            Type::Enum(enum_def) => {
                // A value already of the target enum — the enum itself, or one of its
                // variants narrowed by `discerne`/`adfirma` — needs no construction: the
                // ascription re-types the same runtime value into the target.
                if entries.is_none()
                    && let Some(source_ty) = source.ty
                    && (match self.normalized_type(source_ty) {
                        Type::Enum(source_enum) => *source_enum == *enum_def,
                        Type::Applied(base, _) => {
                            matches!(
                                self.normalized_type(*base),
                                Type::Enum(source_enum) if source_enum == enum_def
                            ) && expr
                                .ty
                                .is_some_and(|result_ty| self.types.equals(result_ty, source_ty))
                        }
                        Type::Struct(variant_def) => {
                            self.context.frozen.enums.variant_parents.get(variant_def) == Some(enum_def)
                        }
                        _ => false,
                    })
                {
                    let operand = self.lower_expr_value(source)?;
                    // A bare generic enum target is contextual: retain the applied
                    // result type recorded by checking rather than erasing its witness.
                    let ty = if let Some(source_ty) = source.ty
                        && matches!(self.normalized_type(source_ty), Type::Applied(..))
                        && expr
                            .ty
                            .is_some_and(|result_ty| self.types.equals(result_ty, source_ty))
                    {
                        MirType::semantic(source_ty)
                    } else {
                        MirType::semantic(target)
                    };
                    return Some(self.assign_temp(MirValueKind::Operand(operand), ty, expr.span));
                }
                let HirExpressionKind::Call(callee, _, args, _) = &source.kind else {
                    self.errors.push(MirError::unsupported(
                        expr.span,
                        "enum construction from non-variant source before aggregate MIR lowering",
                    ));
                    return None;
                };
                let HirExpressionKind::Path(def_id) = &callee.kind else {
                    self.errors.push(MirError::not_yet(
                        expr.span,
                        "enum construction from indirect variant before aggregate MIR lowering",
                    ));
                    return None;
                };
                if !self
                    .context
                    .frozen
                    .enums
                    .variant_parents
                    .contains_key(def_id)
                {
                    self.errors.push(MirError::unsupported(
                        expr.span,
                        "enum construction from non-variant call before aggregate MIR lowering",
                    ));
                    return None;
                }
                let mut lowered_args = Vec::with_capacity(args.len());
                for arg in args {
                    lowered_args.push(self.lower_marked_call_arg(arg)?);
                }
                let fields = self.variant_payload(*def_id, lowered_args, expr.span);
                // A generic enum written bare (`∷ Cista`) carries the raw head in `target`;
                // the checker's contextual instantiation records the applied type
                // (`Cista<numerus>`) on the expression. Construct at the applied type so
                // validation can substitute payload parameters, mirroring the struct path.
                let ty = self
                    .expr_ty(expr)
                    .filter(|ty| match self.types.get(ty.semantic_id()) {
                        Type::Applied(base, _) => matches!(
                            self.types.get(*base),
                            Type::Enum(applied_enum) if *applied_enum == *enum_def
                        ),
                        _ => false,
                    })
                    .unwrap_or(MirType::semantic(target));
                Some(self.construct_temp(MirAggregateKind::EnumVariant(*def_id), fields, ty, expr.span))
            }
            _ => {
                if entries.is_some() {
                    self.errors
                        .push(MirError::not_yet(expr.span, "verte cast before aggregate MIR lowering"));
                    return None;
                }
                let operand = self.lower_expr_value(source)?;
                let ty = MirType::semantic(target);
                if let Some(conversion) = self.scalar_ascription_cast(source.ty, target) {
                    return Some(self.runtime_call_value(
                        MirIntrinsic::Convert(conversion),
                        vec![operand],
                        ty,
                        expr.span,
                    ));
                }
                Some(self.assign_temp(MirValueKind::Operand(operand), ty, expr.span))
            }
        }
    }

    /// Lower tuple ascription or braced (`complex<T> { re ← ..., im ← ... }`,
    /// `cf32 {}`) complex construction into `MirAggregateKind::Complex` with ordered `[re, im]` operands.
    fn lower_verte_complex(
        &mut self,
        source: &HirExpression,
        target: TypeId,
        component: TypeId,
        entries: Option<&Vec<HirObjectField>>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let mir_ty = MirType::semantic(target);
        let comp_ty = MirType::semantic(component);
        if let Some(entries) = entries {
            if entries.is_empty() {
                let zero = self.assign_temp(
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(0.0))),
                    comp_ty,
                    expr.span,
                );
                return Some(self.construct_temp(
                    MirAggregateKind::Complex,
                    MirAggregateFields::Ordered(vec![
                        MirAggregateItem::Operand(zero.clone()),
                        MirAggregateItem::Operand(zero),
                    ]),
                    mir_ty,
                    expr.span,
                ));
            }
            let mut re_op: Option<MirOperand> = None;
            let mut im_op: Option<MirOperand> = None;
            let mut spread_base: Option<MirPlace> = None;
            for field in entries {
                match &field.key {
                    HirObjectKey::Ident(name) | HirObjectKey::String(name) => {
                        let key = self.context.interner.map(|i| i.resolve(*name));
                        let Some(val_expr) = field.value.as_ref() else {
                            continue;
                        };
                        let lowered = self.lower_expr_value(val_expr)?;
                        match key {
                            Some("re") => re_op = Some(lowered),
                            Some("im") => im_op = Some(lowered),
                            _ => {}
                        }
                    }
                    HirObjectKey::Spread(base_expr) => {
                        let base_val = self.lower_expr_value(base_expr)?;
                        spread_base = Some(self.materialize_operand_place(base_val, mir_ty, base_expr.span));
                    }
                    HirObjectKey::Computed(_) => {}
                }
            }
            let re = match re_op {
                Some(op) => op,
                None => {
                    if let Some(base) = &spread_base {
                        let mut p = base.clone();
                        p.projections
                            .push(MirProjection::ComplexPart(radix_mir::MirComplexPart::Real));
                        MirOperand::Place(p)
                    } else {
                        self.assign_temp(
                            MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(0.0))),
                            comp_ty,
                            expr.span,
                        )
                    }
                }
            };
            let im = match im_op {
                Some(op) => op,
                None => {
                    if let Some(base) = &spread_base {
                        let mut p = base.clone();
                        p.projections
                            .push(MirProjection::ComplexPart(radix_mir::MirComplexPart::Imag));
                        MirOperand::Place(p)
                    } else {
                        self.assign_temp(
                            MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(0.0))),
                            comp_ty,
                            expr.span,
                        )
                    }
                }
            };
            return Some(self.construct_temp(
                MirAggregateKind::Complex,
                MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(re), MirAggregateItem::Operand(im)]),
                mir_ty,
                expr.span,
            ));
        }
        if let HirExpressionKind::Tuple(elements, _) = &source.kind
            && elements.len() == 2
        {
            let re = self.lower_expr_value(&elements[0])?;
            let im = self.lower_expr_value(&elements[1])?;
            return Some(self.construct_temp(
                MirAggregateKind::Complex,
                MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(re), MirAggregateItem::Operand(im)]),
                mir_ty,
                expr.span,
            ));
        }
        if source
            .ty
            .is_some_and(|src_ty| self.types.equals(src_ty, target))
        {
            return self.lower_expr_value(source);
        }
        self.errors.push(MirError::unsupported(
            expr.span,
            "complex construction source shape unsupported before MIR lowering",
        ));
        None
    }

    /// Lower a struct construction whose cast target is the struct (or the
    /// struct applied to type/size arguments) to a struct aggregate.
    ///
    /// Requires object entries, except for a source already typed as the target:
    /// that ascription is the value and lowers as itself. A matching applied
    /// expression type overrides a bare target so later specialization sees
    /// inferred arguments. Missing expression typing is diagnosed even if the
    /// target supplies a fallback. Field merging precedes construction and the
    /// optional `creo` call.
    fn lower_verte_struct(
        &mut self,
        def_id: DefId,
        source: &HirExpression,
        target: TypeId,
        entries: Option<&Vec<HirObjectField>>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        // A value already of the target type (`mk(1) ∷ Box<numerus>`, a literal
        // `C { … } ∷ C<numerus>`) has no entries to construct from: it is the value,
        // whether the target was written bare or applied. The caller's bare-struct
        // arm short-circuits the same fact for `TypeId`-identical pairs.
        // A generic struct literal may still carry its bare nominal source type,
        // while the checked ascription records the inferred application on the
        // enclosing expression. Lower that literal directly at the checked type
        // so its named fields validate against substituted field carriers.
        if entries.is_none()
            && let HirExpressionKind::Struct(source_def, fields) = &source.kind
            && *source_def == def_id
            && let Some(source_ty) = source.ty
            && matches!(self.normalized_type(source_ty), Type::Struct(source_type_def) if *source_type_def == def_id)
            && matches!(self.normalized_type(target), Type::Applied(base, _)
                if matches!(self.normalized_type(*base), Type::Struct(target_def) if *target_def == def_id))
            && expr
                .ty
                .is_some_and(|result_ty| self.types.equals(result_ty, target))
        {
            return self.lower_struct_literal(def_id, fields, expr);
        }
        if entries.is_none()
            && let Some(source_ty) = source.ty
            && (self.types.equals(source_ty, target)
                || (matches!(self.normalized_type(source_ty), Type::Applied(base, _)
                    if matches!(self.normalized_type(*base), Type::Struct(source_def) if *source_def == def_id))
                    && expr
                        .ty
                        .is_some_and(|result_ty| self.types.equals(result_ty, source_ty)))
                || (matches!(self.normalized_type(source_ty), Type::Struct(source_def) if *source_def == def_id)
                    && matches!(self.normalized_type(target), Type::Applied(base, _)
                        if matches!(self.normalized_type(*base), Type::Struct(target_def) if *target_def == def_id))
                    && expr
                        .ty
                        .is_some_and(|result_ty| self.types.equals(result_ty, target))))
        {
            let operand = self.lower_expr_value(source)?;
            if !self.types.equals(source_ty, target) {
                let ty = self.expr_ty(expr)?;
                return Some(self.assign_temp(MirValueKind::Operand(operand), ty, expr.span));
            }
            return Some(operand);
        }
        let Some(entries) = entries else {
            self.errors.push(MirError::unsupported(
                expr.span,
                "struct construction without object entries before aggregate MIR lowering",
            ));
            return None;
        };
        // A generic struct written bare (`Box { … }`) carries the
        // written raw head in `target`; the checker's contextual
        // instantiation records the applied type (`Box<N>`) on the
        // expression. Construct at the applied type so generic-
        // template instantiation can specialize the temp.
        let ty = self
            .expr_ty(expr)
            .filter(|ty| match self.types.get(ty.semantic_id()) {
                Type::Applied(base, _) => matches!(
                    self.types.get(*base),
                    Type::Struct(expr_def) if *expr_def == def_id
                ),
                _ => false,
            })
            .unwrap_or(MirType::semantic(target));
        let fields = self.lower_struct_object_fields(def_id, Some(ty), entries, expr.span)?;
        let constructed = self.construct_temp(
            MirAggregateKind::Struct(def_id),
            MirAggregateFields::Named(fields),
            ty,
            expr.span,
        );
        self.call_creo_hook(def_id, &constructed, expr.span);
        Some(constructed)
    }

    /// The `∷` ascription cast for a `bivalens` source into a `numerus`
    /// target, or `None` for every other pair.
    ///
    /// Missing source typing also yields `None`. For a supported pair, the
    /// conversion has no store, parameters, recovery, or struct defaults: its
    /// purpose is to give the runner a 0/1 integer rather than a raw boolean.
    /// Other pairs use the caller's target-typed assignment path; this helper
    /// does not establish their semantic legality.
    fn scalar_ascription_cast(&self, source: Option<TypeId>, target: TypeId) -> Option<MirConversion> {
        let source = source?;
        if !matches!(
            self.normalized_type(target),
            Type::Primitive(Primitive::Int | Primitive::Signed) | Type::SizedNumeric(Primitive::Int, _)
        ) {
            return None;
        }
        if !matches!(self.normalized_type(source), Type::Primitive(Primitive::Bool)) {
            return None;
        }
        Some(MirConversion {
            store: None,
            flavor: MirConversionFlavor::Cast,
            source_ty: MirType::semantic(source),
            target_ty: MirType::semantic(target),
            params: Vec::new(),
            recovery: None,
            recovery_block: None,
            struct_defaults: Vec::new(),
        })
    }

    /// Partition object entries into explicit fields and an optional update source.
    ///
    /// Identifier and string keys name fields. Computed keys and absent values are
    /// errors. Spread entries supply the update source; if several reach this helper,
    /// the last is retained. Analysis must enforce the permitted source shape.
    ///
    /// With a spread, the update path supplies omitted fields from the source
    /// instead of applying defaults; `creo` still runs after the new aggregate
    /// is constructed by the caller.
    fn lower_struct_object_fields(
        &mut self,
        def_id: DefId,
        aggregate_ty: Option<MirType>,
        entries: &[HirObjectField],
        span: Span,
    ) -> Option<Vec<MirNamedOperand>> {
        let mut explicit = Vec::with_capacity(entries.len());
        let mut source = None;
        for entry in entries {
            let name = match &entry.key {
                HirObjectKey::Ident(name) | HirObjectKey::String(name) => *name,
                HirObjectKey::Computed(expr) => {
                    self.errors.push(MirError::not_yet(
                        expr.span,
                        "computed struct keys before aggregate MIR lowering",
                    ));
                    return None;
                }
                HirObjectKey::Spread(expr) => {
                    source = Some(expr);
                    continue;
                }
            };
            let value = self.required_object_value(entry, span, "struct")?;
            explicit.push((name, value));
        }
        match source {
            Some(source) => self.lower_struct_update_fields(def_id, &explicit, source),
            None => {
                self.materialize_struct_fields(def_id, aggregate_ty, &explicit, &StructFieldFill::Construction, span)
            }
        }
    }

    /// Labelled record literal entries, in written order (the runner renders a
    /// record in that order). A spread entry is the copy-with-changes source;
    /// computed keys and missing values are rejected. Analysis must establish
    /// unique labels, completeness, and source identity against `field_tys`.
    /// Numeric literal entries take their field's sized carrier when present
    /// in that map, exactly as tuple elements do.
    fn lower_record_object_fields(
        &mut self,
        entries: &[HirObjectField],
        field_tys: &FxHashMap<Symbol, TypeId>,
        span: Span,
    ) -> Option<Vec<MirNamedOperand>> {
        let mut explicit = Vec::with_capacity(entries.len());
        let mut source = None;
        for entry in entries {
            match &entry.key {
                HirObjectKey::Ident(name) | HirObjectKey::String(name) => {
                    let value = self.required_object_value(entry, span, "record")?;
                    explicit.push((*name, value));
                }
                HirObjectKey::Computed(expr) => {
                    self.errors.push(MirError::not_yet(
                        expr.span,
                        "computed record keys before aggregate MIR lowering",
                    ));
                    return None;
                }
                HirObjectKey::Spread(expr) => {
                    source = Some(expr);
                }
            }
        }
        match source {
            Some(source) => self.lower_record_update_fields(field_tys, &explicit, source),
            None => self.lower_record_explicit_fields(field_tys, &explicit),
        }
    }

    /// Lower the named entries of a record literal at their field carriers.
    fn lower_record_explicit_fields(
        &mut self,
        field_tys: &FxHashMap<Symbol, TypeId>,
        explicit: &[(Symbol, &HirExpression)],
    ) -> Option<Vec<MirNamedOperand>> {
        let mut fields = Vec::with_capacity(explicit.len());
        for (name, value) in explicit {
            let lowered = self.lower_expr_value(value)?;
            let lowered = match field_tys.get(name).copied() {
                Some(field_ty) if is_numeric_literal(value) && self.takes_sized_member_type(field_ty) => {
                    self.assign_temp(MirValueKind::Operand(lowered), MirType::semantic(field_ty), value.span)
                }
                _ => lowered,
            };
            fields.push(MirNamedOperand { name: *name, value: lowered });
        }
        Some(fields)
    }

    /// Lower record copy-with-changes (`record { … } ex source`).
    ///
    /// Explicit entries evaluate first, then the source is lowered to a
    /// projectable place. Omitted bounded value fields are duplicated; other
    /// fields retain their existing projection semantics.
    fn lower_record_update_fields(
        &mut self,
        field_tys: &FxHashMap<Symbol, TypeId>,
        explicit: &[(Symbol, &HirExpression)],
        source: &HirExpression,
    ) -> Option<Vec<MirNamedOperand>> {
        let supplied: FxHashSet<_> = explicit.iter().map(|(name, _)| *name).collect();
        let mut fields = self.lower_record_explicit_fields(field_tys, explicit)?;
        let base = self.lower_projectable_place(source)?;
        let mut names: Vec<_> = field_tys.keys().copied().collect();
        names.sort_by_key(|name| name.0);
        for name in names {
            if supplied.contains(&name) {
                continue;
            }
            let mut place = base.clone();
            place.projections.push(MirProjection::Field(name));
            let mut value = MirOperand::Place(place);
            let ty = field_tys[&name];
            let mut bare = ty;
            while let Type::Alias(_, inner) | Type::Option(inner) = self.types.get(bare) {
                bare = *inner;
            }
            let (marker, bare) = self.types.peel_access_marker(bare);
            if marker.is_none() && self.types.is_explicit_value(bare) {
                value =
                    self.runtime_call_value(MirIntrinsic::Duplicate, vec![value], MirType::semantic(ty), source.span);
            }
            fields.push(MirNamedOperand { name, value });
        }
        Some(fields)
    }

    /// Lower copy-with-changes (`Genus { … } ex source`).
    ///
    /// Overrides evaluate first, then the source is lowered to a projectable
    /// place. Omitted fields come from that place, never from defaults. Fields
    /// classified by `field_needs_value_copy` pass through `Duplicate` rather
    /// than directly reusing the field operand.
    ///
    /// Local declarations provide field order; imported field-type metadata
    /// falls back to symbol-ID order. Missing metadata or failed child/place
    /// lowering returns `None`.
    fn lower_struct_update_fields(
        &mut self,
        def_id: DefId,
        explicit: &[(radix_lexer::Symbol, &HirExpression)],
        source: &HirExpression,
    ) -> Option<Vec<MirNamedOperand>> {
        let mut supplied = FxHashSet::default();
        let mut fields = Vec::with_capacity(explicit.len());
        for (name, value) in explicit {
            supplied.insert(*name);
            fields.push(MirNamedOperand { name: *name, value: self.lower_expr_value(value)? });
        }
        let base = self.lower_projectable_place(source)?;
        let names: Vec<(radix_lexer::Symbol, TypeId)> =
            if let Some(field_defs) = self.context.body_tables.structs.get(&def_id) {
                field_defs
                    .iter()
                    .map(|field| (field.name, field.ty))
                    .collect()
            } else if let Some(field_types) = self.context.body_tables.struct_field_types.get(&def_id) {
                let mut names: Vec<_> = field_types
                    .iter()
                    .map(|(name, ty)| (*name, ty.semantic_id()))
                    .collect();
                names.sort_by_key(|(name, _)| name.0);
                names
            } else {
                self.errors.push(MirError::unsupported(
                    source.span,
                    "copy-with-changes source of a genus without field metadata",
                ));
                return None;
            };
        for (name, ty) in names {
            if supplied.contains(&name) {
                continue;
            }
            let mut place = base.clone();
            place.projections.push(MirProjection::Field(name));
            let mut value = MirOperand::Place(place);
            if self.field_needs_value_copy(ty) {
                // Nullable field metadata describes an optional storage carrier even when the
                // declaration's type is the bare payload. Duplicate the carrier, including nil.
                let nullable = self
                    .context
                    .body_tables
                    .nullable_struct_fields
                    .get(&def_id)
                    .is_some_and(|fields| fields.contains(&name));
                let copy_ty = if nullable && self.types.nullable_inner(ty).is_none() {
                    self.types.find_equal(&Type::Option(ty))?
                } else {
                    ty
                };
                value = self.runtime_call_value(
                    MirIntrinsic::Duplicate,
                    vec![value],
                    MirType::semantic(copy_ty),
                    source.span,
                );
            }
            fields.push(MirNamedOperand { name, value });
        }
        Some(fields)
    }

    /// Classify inherited fields that need `Duplicate` on copy-with-changes.
    ///
    /// Peel aliases and options, then accept bare structs, records, tuples, or
    /// the containers recognized by `TypeTable::is_aliasing_container`, the
    /// register-class vectors and matrices, and the unmarked bounded explicit
    /// values (operator ruling, issue 3566): those are values too, so an
    /// inherited field of one must still be duplicated instead of shared.
    /// Other wrappers, including applied nominal types and unions, are not
    /// traversed. This predicate selects a runtime copy; it does not emit one
    /// or recursively inspect a struct's field definitions.
    fn field_needs_value_copy(&self, ty: TypeId) -> bool {
        let mut ty = ty;
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) | Type::Option(inner) => ty = *inner,
                Type::Struct(_) | Type::Record(_) | Type::Tuple(_) => return true,
                _ => {
                    let (marker, bare) = self.types.peel_access_marker(ty);
                    return self.types.binds_by_sharing(ty)
                        || (marker.is_none() && self.types.is_explicit_value(bare))
                        || self.types.is_register_class_value(ty);
                }
            }
        }
    }

    /// Merge explicit struct fields with the omitted-field policy in `fill`.
    ///
    /// Explicit values evaluate first in input order, without deduplication.
    /// Local declaration order then selects absent defaults: construction uses
    /// `init`, otherwise nil for `sponte`, otherwise leaves the field absent;
    /// all-zero uses `type_zero_operand` instead. With no local declaration,
    /// construction uses imported defaults and all-zero uses field-type maps.
    /// No available metadata means no extra fields, not an error here. Imported
    /// defaults retain their metadata order; imported all-zero fields follow a
    /// hash-map iteration order and have no declaration-order guarantee.
    ///
    /// `def_id` and field symbols must use this context's identity namespace.
    /// Empty output is legitimate for a fieldless struct but does not prove
    /// completeness. This helper neither constructs a value nor calls `creo`.
    ///
    /// # Errors
    ///
    /// Returns `None` when an explicit/default expression or type zero fails
    /// to lower. Earlier emitted statements and diagnostics remain in place.
    pub(super) fn materialize_struct_fields(
        &mut self,
        def_id: DefId,
        aggregate_ty: Option<MirType>,
        explicit: &[(radix_lexer::Symbol, &HirExpression)],
        fill: &StructFieldFill,
        span: Span,
    ) -> Option<Vec<MirNamedOperand>> {
        let mut supplied = FxHashSet::default();
        let mut fields = Vec::new();
        for (name, value) in explicit {
            supplied.insert(*name);
            fields.push(MirNamedOperand { name: *name, value: self.lower_expr_value(value)? });
        }

        let applied_bindings = self.applied_struct_field_bindings(def_id, aggregate_ty);
        let type_index = applied_bindings
            .as_ref()
            .map(|_| radix_mir::generic::ExistingTypeIndex::build(self.types));

        if let Some(field_defs) = self.context.body_tables.structs.get(&def_id).cloned() {
            for field in field_defs {
                if supplied.contains(&field.name) {
                    continue;
                }
                let value = match fill {
                    StructFieldFill::AllZero => {
                        let field_ty = self.substitute_applied_struct_field_ty(
                            MirType::semantic(field.ty),
                            applied_bindings.as_ref(),
                            type_index.as_ref(),
                            span,
                        );
                        self.type_zero_operand(field_ty.semantic_id(), span)?
                    }
                    StructFieldFill::Construction => {
                        if let Some(init) = &field.init {
                            self.lower_struct_default_expr(init, applied_bindings.as_ref(), type_index.as_ref(), span)?
                        } else if field.sponte {
                            // The field's own optional flag rides the aggregate
                            // metadata, so the bare nil needs no typed slot here.
                            self.omitted_optional_operand(None, span)
                        } else {
                            continue;
                        }
                    }
                };
                fields.push(MirNamedOperand { name: field.name, value });
            }
        } else if matches!(fill, StructFieldFill::Construction) {
            if let Some(defaults) = self
                .context
                .frozen
                .consts
                .imported_struct_defaults
                .get(&def_id)
                .cloned()
            {
                for (name, init) in defaults {
                    if supplied.contains(&name) {
                        continue;
                    }
                    let value =
                        self.lower_struct_default_expr(&init, applied_bindings.as_ref(), type_index.as_ref(), span)?;
                    fields.push(MirNamedOperand { name, value });
                }
            }
        } else if matches!(fill, StructFieldFill::AllZero) {
            // Named fields carry identity independently of vector position. This
            // path has only a field-type map, unlike the ordered local declarations.
            // Fill every known field so an imported zero is not a hollow aggregate.
            if let Some(field_types) = self
                .context
                .body_tables
                .struct_field_types
                .get(&def_id)
                .cloned()
            {
                for (name, ty) in field_types {
                    if supplied.contains(&name) {
                        continue;
                    }
                    let field_ty = self.substitute_applied_struct_field_ty(
                        ty,
                        applied_bindings.as_ref(),
                        type_index.as_ref(),
                        span,
                    );
                    let value = self.type_zero_operand(field_ty.semantic_id(), span)?;
                    fields.push(MirNamedOperand { name, value });
                }
            }
        }

        Some(fields)
    }

    fn applied_struct_field_bindings(
        &self,
        def_id: DefId,
        aggregate_ty: Option<MirType>,
    ) -> Option<(
        radix_mir::MirGenericBindings,
        radix_mir::generic::MirShapeBindings,
        radix_mir::MirPolicyBindings,
    )> {
        let ty = aggregate_ty?;
        let Type::Applied(base, args) = self.types.get(ty.semantic_id()) else {
            return None;
        };
        let Type::Struct(struct_def) = self.types.get(*base) else {
            return None;
        };
        if *struct_def != def_id {
            return None;
        }
        let params = self
            .context
            .frozen
            .dispatch
            .struct_type_params
            .get(&def_id)?;
        if params.len() != args.len() {
            return None;
        }
        let mut type_bindings = radix_mir::MirGenericBindings::default();
        let mut shape_bindings = radix_mir::generic::MirShapeBindings::default();
        let mut policy_bindings = radix_mir::MirPolicyBindings::default();
        let mut non_identity = false;
        for (param, arg) in params.iter().zip(args.iter()) {
            match arg {
                radix_types::AppliedArg::Type(id) => {
                    if !matches!(self.types.get(*id), Type::Param(sym) if *sym == *param) {
                        non_identity = true;
                    }
                    type_bindings.insert(*param, MirType::semantic(*id));
                }
                radix_types::AppliedArg::Size(index) => {
                    if !matches!(self.types.get_index(*index), radix_types::IndexExpr::Param(sym) if *sym == *param) {
                        non_identity = true;
                    }
                    shape_bindings.insert(*param, *index);
                }
                radix_types::AppliedArg::Policy(radix_types::GenericPolicyArg::Policy(sym)) => {
                    non_identity = true;
                    policy_bindings.insert(*param, *sym);
                }
                radix_types::AppliedArg::Policy(_) => {}
            }
        }
        non_identity.then_some((type_bindings, shape_bindings, policy_bindings))
    }

    fn substitute_applied_struct_field_ty(
        &self,
        ty: MirType,
        bindings: Option<&(
            radix_mir::MirGenericBindings,
            radix_mir::generic::MirShapeBindings,
            radix_mir::MirPolicyBindings,
        )>,
        index: Option<&radix_mir::generic::ExistingTypeIndex>,
        span: Span,
    ) -> MirType {
        let (Some((types, shapes, policies)), Some(index)) = (bindings, index) else {
            return ty;
        };
        if !radix_mir::type_contains_param(self.types, ty.semantic_id()) {
            return ty;
        }
        radix_mir::instantiate_existing_generic_type_with_policies(self.types, ty, types, shapes, policies, span, index)
            .unwrap_or(ty)
    }

    fn lower_struct_default_expr(
        &mut self,
        init: &HirExpression,
        bindings: Option<&(
            radix_mir::MirGenericBindings,
            radix_mir::generic::MirShapeBindings,
            radix_mir::MirPolicyBindings,
        )>,
        index: Option<&radix_mir::generic::ExistingTypeIndex>,
        span: Span,
    ) -> Option<MirOperand> {
        let Some(bindings) = bindings else {
            return self.lower_expr_value(init);
        };
        let temp_start = self.temps.len();
        let block_start = self.blocks.len();
        let start_block = self
            .storage
            .frontier
            .current()
            .map(|id| (id, self.blocks[id.0 as usize].statements.len()));
        let value = self.lower_expr_value(init)?;
        for idx in temp_start..self.temps.len() {
            let ty = self.temps[idx].ty;
            self.temps[idx].ty = self.substitute_applied_struct_field_ty(ty, Some(bindings), index, span);
        }
        if let Some((block_id, stmt_start)) = start_block {
            let stmt_end = self.blocks[block_id.0 as usize].statements.len();
            for idx in stmt_start..stmt_end {
                let stmt_ty = match &self.blocks[block_id.0 as usize].statements[idx].kind {
                    MirStatementKind::Assign { value, .. } => Some((0u8, value.ty)),
                    MirStatementKind::Construct { aggregate, .. } => Some((1u8, aggregate.ty)),
                    MirStatementKind::RuntimeCall { call, .. } => Some((2u8, call.return_ty)),
                    MirStatementKind::Call { .. } => None,
                };
                if let Some((kind, ty)) = stmt_ty {
                    let updated = self.substitute_applied_struct_field_ty(ty, Some(bindings), index, span);
                    match (&mut self.blocks[block_id.0 as usize].statements[idx].kind, kind) {
                        (MirStatementKind::Assign { value, .. }, 0) => value.ty = updated,
                        (MirStatementKind::Construct { aggregate, .. }, 1) => aggregate.ty = updated,
                        (MirStatementKind::RuntimeCall { call, .. }, 2) => call.return_ty = updated,
                        _ => {}
                    }
                }
            }
        }
        for block_idx in block_start..self.blocks.len() {
            let stmt_end = self.blocks[block_idx].statements.len();
            for idx in 0..stmt_end {
                let stmt_ty = match &self.blocks[block_idx].statements[idx].kind {
                    MirStatementKind::Assign { value, .. } => Some((0u8, value.ty)),
                    MirStatementKind::Construct { aggregate, .. } => Some((1u8, aggregate.ty)),
                    MirStatementKind::RuntimeCall { call, .. } => Some((2u8, call.return_ty)),
                    MirStatementKind::Call { .. } => None,
                };
                if let Some((kind, ty)) = stmt_ty {
                    let updated = self.substitute_applied_struct_field_ty(ty, Some(bindings), index, span);
                    match (&mut self.blocks[block_idx].statements[idx].kind, kind) {
                        (MirStatementKind::Assign { value, .. }, 0) => value.ty = updated,
                        (MirStatementKind::Construct { aggregate, .. }, 1) => aggregate.ty = updated,
                        (MirStatementKind::RuntimeCall { call, .. }, 2) => call.return_ty = updated,
                        _ => {}
                    }
                }
            }
        }
        Some(value)
    }

    /// Lower key/value pairs in written order, evaluating computed keys first.
    ///
    /// Bare identifier and string keys become string constants; no name lookup is
    /// performed. Map spreads and missing values are diagnosed and return `None`.
    fn lower_map_object_fields(&mut self, entries: &[HirObjectField], span: Span) -> Option<Vec<MirKeyValueOperand>> {
        let mut fields = Vec::with_capacity(entries.len());
        for entry in entries {
            let key = match &entry.key {
                HirObjectKey::Ident(name) | HirObjectKey::String(name) => {
                    MirOperand::Constant(MirConstant::String(*name))
                }
                HirObjectKey::Computed(expr) => self.lower_expr_value(expr)?,
                HirObjectKey::Spread(expr) => {
                    self.errors
                        .push(MirError::not_yet(expr.span, "map spread before aggregate MIR lowering"));
                    return None;
                }
            };
            let value = self.required_object_value(entry, span, "map")?;
            fields.push(MirKeyValueOperand { key, value: self.lower_expr_value(value)? });
        }
        Some(fields)
    }

    /// Lower an embedded JSON literal at its analyzed collection/document type.
    ///
    /// Maps/ledgers and `json` require an object, and arrays require an array.
    /// `valor` accepts objects, arrays, and scalars. Nested containers always
    /// use `valor` carriers; scalar leaves become MIR constants. The literal's
    /// symbols must belong to the builder's interner, and `span` is shared by
    /// synthesized nested values. No JSON parser runs here. Target dispatch uses
    /// the outer type directly: alias, option, and union wrappers do not select
    /// an aggregate branch. Member key/value types are not propagated into
    /// nested containers; compatibility is left to MIR validation.
    ///
    /// # Errors
    ///
    /// `ty: None`, a mismatched JSON shape, or an unsupported target type is
    /// diagnosed and returns `None`; nested lowering failures propagate.
    pub(super) fn lower_json_value_literal(
        &mut self,
        value: &radix_syntax::JsonValue,
        ty: Option<TypeId>,
        span: Span,
    ) -> Option<MirOperand> {
        let Some(type_id) = ty else {
            self.errors
                .push(MirError::missing_type(span, "JSON valor literal"));
            return None;
        };
        let mir_ty = MirType::semantic(type_id);
        match self.types.get(type_id) {
            Type::Map(_, _) | Type::Ledger(_, _) => {
                let radix_syntax::JsonValue::Object(members) = value else {
                    self.errors.push(MirError::unsupported(
                        span,
                        "JSON valor map literal without object shape before aggregate MIR lowering",
                    ));
                    return None;
                };
                let fields = self.lower_json_map_members(members, span)?;
                Some(self.construct_temp(MirAggregateKind::Map, MirAggregateFields::Keyed(fields), mir_ty, span))
            }
            Type::Array(_) => {
                let radix_syntax::JsonValue::Array(items) = value else {
                    self.errors.push(MirError::unsupported(
                        span,
                        "JSON valor array literal without array shape before aggregate MIR lowering",
                    ));
                    return None;
                };
                let fields = self.lower_json_array_items(items, span)?;
                Some(self.construct_temp(MirAggregateKind::Array, MirAggregateFields::Ordered(fields), mir_ty, span))
            }
            Type::Primitive(Primitive::Value) => match value {
                radix_syntax::JsonValue::Object(members) => {
                    let fields = self.lower_json_map_members(members, span)?;
                    Some(self.construct_temp(MirAggregateKind::Map, MirAggregateFields::Keyed(fields), mir_ty, span))
                }
                radix_syntax::JsonValue::Array(items) => {
                    let fields = self.lower_json_array_items(items, span)?;
                    Some(self.construct_temp(
                        MirAggregateKind::Array,
                        MirAggregateFields::Ordered(fields),
                        mir_ty,
                        span,
                    ))
                }
                scalar => self.lower_json_value(scalar, span),
            },
            Type::Primitive(Primitive::Json) => {
                if let radix_syntax::JsonValue::Object(members) = value {
                    let fields = self.lower_json_map_members(members, span)?;
                    Some(self.construct_temp(MirAggregateKind::Map, MirAggregateFields::Keyed(fields), mir_ty, span))
                } else {
                    self.errors.push(MirError::unsupported(
                        span,
                        "JSON document literal without object shape before MIR lowering",
                    ));
                    None
                }
            }
            _ => {
                self.errors.push(MirError::unsupported(
                    span,
                    "JSON valor literal without aggregate target type before runtime valor MIR lowering",
                ));
                None
            }
        }
    }

    /// Preserve JSON member order and symbol keys while recursively lowering values.
    ///
    /// An empty member list represents an empty map, not missing object syntax.
    fn lower_json_map_members(
        &mut self,
        members: &[radix_syntax::JsonMember],
        span: Span,
    ) -> Option<Vec<MirKeyValueOperand>> {
        let mut fields = Vec::with_capacity(members.len());
        for member in members {
            let key = MirOperand::Constant(MirConstant::String(member.key));
            let value = self.lower_json_value(&member.value, span)?;
            fields.push(MirKeyValueOperand { key, value });
        }
        Some(fields)
    }

    /// Retain JSON array order, recursively constructing any nested containers.
    fn lower_json_array_items(
        &mut self,
        items: &[radix_syntax::JsonValue],
        span: Span,
    ) -> Option<Vec<MirAggregateItem>> {
        let mut fields = Vec::with_capacity(items.len());
        for item in items {
            fields.push(MirAggregateItem::Operand(self.lower_json_value(item, span)?));
        }
        Some(fields)
    }

    /// Use constants for JSON scalars and `valor`-typed temps for nested containers.
    ///
    /// The enclosing literal's span is reused because these embedded values do not
    /// carry separate HIR expression spans.
    fn lower_json_value(&mut self, value: &radix_syntax::JsonValue, span: Span) -> Option<MirOperand> {
        match value {
            radix_syntax::JsonValue::String(sym) => Some(MirOperand::Constant(MirConstant::String(*sym))),
            radix_syntax::JsonValue::Int(value) => Some(MirOperand::Constant(MirConstant::Int(*value))),
            radix_syntax::JsonValue::Float(value) => Some(MirOperand::Constant(MirConstant::Float(*value))),
            radix_syntax::JsonValue::Bool(value) => Some(MirOperand::Constant(MirConstant::Bool(*value))),
            radix_syntax::JsonValue::Null => Some(MirOperand::Constant(MirConstant::Nil)),
            radix_syntax::JsonValue::Object(members) => {
                let fields = self.lower_json_map_members(members, span)?;
                let ty = MirType::semantic(self.types.primitive(Primitive::Value));
                Some(self.construct_temp(MirAggregateKind::Map, MirAggregateFields::Keyed(fields), ty, span))
            }
            radix_syntax::JsonValue::Array(items) => {
                let fields = self.lower_json_array_items(items, span)?;
                let ty = MirType::semantic(self.types.primitive(Primitive::Value));
                Some(self.construct_temp(MirAggregateKind::Array, MirAggregateFields::Ordered(fields), ty, span))
            }
        }
    }

    /// Borrow an entry value or diagnose unsupported valueless object syntax.
    ///
    /// The caller's aggregate span is used for the diagnostic. This is not shorthand
    /// field resolution: analysis must already have supplied an expression.
    fn required_object_value<'a>(
        &mut self,
        entry: &'a HirObjectField,
        span: Span,
        aggregate_kind: &'static str,
    ) -> Option<&'a HirExpression> {
        if let Some(value) = &entry.value {
            Some(value)
        } else {
            self.errors.push(MirError::unsupported(
                span,
                format!("{aggregate_kind} field without value before aggregate MIR lowering"),
            ));
            None
        }
    }

    /// Whether an aggregate member slot requires a numeric literal at its own
    /// sized carrier: a sized numeric (signed/unsigned/decimal), a float
    /// width, a ranged integer, or a wrapping/saturating word (whose store
    /// reduces at the temp).
    ///
    /// Access markers and normalized aliases do not change this decision.
    /// `lower_call_arg_value` uses the corresponding classification at call
    /// boundaries; no literal range check is performed by this predicate.
    fn takes_sized_member_type(&self, member_ty: TypeId) -> bool {
        match self.normalized_type(self.types.peel_access_marker(member_ty).1) {
            Type::SizedNumeric(Primitive::Int, width) => width.integer_range().is_some() || width.is_decimal(),
            Type::SizedNumeric(Primitive::Float, _)
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. } => true,
            _ => false,
        }
    }
}

/// Whether a HIR expression is an integer or decimal literal, the elements an
/// aggregate member slot re-types to its sized carrier.
fn is_numeric_literal(expr: &HirExpression) -> bool {
    matches!(
        expr.kind,
        HirExpressionKind::Literal(
            HirLiteral::Int(_)
                | HirLiteral::Infinity
                | HirLiteral::NaN
                | HirLiteral::Float(_)
                | HirLiteral::FloatText { .. },
        )
    )
}
