//! Materialize a rectangular space lane directly from its launch ordinal.
//!
//! Ordinary scalar axes, bounded fixed-layout nested ordinary point axes (up to
//! [`MAX_NESTED_SPACE_DEPTH`]), and bounded static mapping coordinates classified
//! by [`radix_types::space_mapping_device`] are all decoded into scalar locals.
//! No input population buffer and no `MirAggregateKind::Point` aggregate are
//! emitted for device lanes or virtual space reductions.

use super::lane_form::lane_word;
use super::*;
use crate::lower::space::SpaceLoweringDescriptor;
use radix_types::space::MAX_NESTED_SPACE_DEPTH;
use radix_types::space_mapping_device::{MappingCarrierWidth, MappingDeviceClass, MappingSource, classify_mapping};
use radix_types::{SpaceAxisDomain, SpaceAxisSpec, SpaceDomainSpec, SpacePredicateExpr, SpacePredicateProjectionStep};

/// Scalarized value of one axis inside a virtual space lane or reduction.
#[derive(Clone, Debug)]
pub(in crate::lower) enum VirtualAxisValue {
    /// A single ordinary scalar coordinate local.
    Scalar { local: MirLocalId },
    /// A checked unsigned ordinal digit for a bounded static mapping axis.
    /// Kept distinct from ordinary scalar axes so it cannot be read or bound
    /// as a whole `point<Mapping>` aggregate before mapping-application lowering lands.
    MappingOrdinal {
        local: MirLocalId,
        #[allow(dead_code)]
        carrier: MappingCarrierWidth,
    },
    /// A nested ordinary point axis whose inner axes are recursively scalarized.
    Nested {
        domain: SpaceDomainSpec,
        fields: Vec<VirtualAxisValue>,
    },
}

/// Checked extent plan for one axis of a virtual space lane or reduction.
#[derive(Clone, Debug)]
pub(in crate::lower) enum VirtualAxisExtentPlan {
    /// Concrete ordinary axis (values, int range, or nested ordinary space with compact length).
    Concrete(i64),
    /// Concrete bounded static mapping axis classified as a single-integer ordinal table.
    BoundedMapping { extent: i64, carrier: MappingCarrierWidth },
    /// Concrete singleton mapping axis (`|domain| == 0` or `|codomain| == 1`), ordinal `0`.
    SingletonMapping,
    /// Symbolic int-range axis bounded by a matching tensor shape witness (flat only).
    SymbolicParam {
        name: Symbol,
        start: i128,
        inclusive_add_one: bool,
    },
}

impl VirtualAxisExtentPlan {
    pub(in crate::lower) fn concrete_i64(&self) -> Option<i64> {
        match self {
            Self::Concrete(extent) | Self::BoundedMapping { extent, .. } => Some(*extent),
            Self::SingletonMapping => Some(1),
            Self::SymbolicParam { .. } => None,
        }
    }
}

/// Checked fixed-layout or witness-backed plan for a virtual space lane or reduction.
#[derive(Clone, Debug)]
pub(in crate::lower) struct VirtualSpacePlan {
    pub(in crate::lower) spec: SpaceDomainSpec,
    pub(in crate::lower) axes: Vec<VirtualAxisExtentPlan>,
    pub(in crate::lower) is_empty: bool,
    pub(in crate::lower) is_constantly_false: bool,
    pub(in crate::lower) requires_membership_guard: bool,
}

impl VirtualSpacePlan {
    pub(in crate::lower) fn rank(&self) -> usize {
        self.axes.len()
    }

    pub(in crate::lower) fn extents_u64(&self) -> Option<Vec<u64>> {
        self.axes
            .iter()
            .map(|plan| plan.concrete_i64().and_then(|v| u64::try_from(v).ok()))
            .collect()
    }
}

/// Recorded prior entries in `lane_point_fields` / `lane_point_nested_fields` so nested
/// scopes restore cleanly on exit.
struct SavedVirtualFieldBindings {
    flat: Vec<((DefId, Symbol), Option<MirLocalId>)>,
    nested: Vec<((DefId, Vec<Symbol>), Option<MirLocalId>)>,
}

/// Resolve a [`SpacePredicateExpr::Projection`] step sequence directly to a scalarized
/// local inside `virtual_values`, emitting zero `MirProjection::Field` projections.
pub(in crate::lower) fn resolve_virtual_projection_local(
    values: &[VirtualAxisValue],
    domain: &SpaceDomainSpec,
    axis_order: usize,
    steps: &[SpacePredicateProjectionStep],
    errors: &mut Vec<MirError>,
    span: Span,
) -> Option<MirLocalId> {
    let mut current = values.get(axis_order)?;
    let _outer_axis = domain.axes.get(axis_order)?;
    for step in steps {
        match step {
            SpacePredicateProjectionStep::Axis { order, name } => {
                let VirtualAxisValue::Nested { domain: inner_domain, fields } = current else {
                    errors.push(MirError::not_yet(
                        span,
                        "virtual space nested projection requires an ordinary nested point axis",
                    ));
                    return None;
                };
                let Some(inner_axis) = inner_domain.axes.get(*order as usize) else {
                    errors.push(MirError::not_yet(span, "nested point projection inner axis out of range"));
                    return None;
                };
                if inner_axis.name != *name {
                    errors.push(MirError::not_yet(span, "nested point projection axis name mismatch"));
                    return None;
                }
                current = fields.get(*order as usize)?;
            }
            SpacePredicateProjectionStep::Method { .. } => {
                errors.push(MirError::not_yet(
                    span,
                    "nested point method projection in virtual space predicate",
                ));
                return None;
            }
        }
    }
    match current {
        VirtualAxisValue::Scalar { local } => Some(*local),
        VirtualAxisValue::MappingOrdinal { .. } => {
            errors.push(MirError::not_yet(
                span,
                "virtual space predicate referencing mapping coordinate",
            ));
            None
        }
        VirtualAxisValue::Nested { .. } => {
            errors.push(MirError::not_yet(
                span,
                "virtual space predicate requires scalar projection leaf",
            ));
            None
        }
    }
}

fn predicate_references_axes(pred: &SpacePredicateExpr, blocked_axes: &[bool]) -> bool {
    match pred {
        SpacePredicateExpr::Value(_) => false,
        SpacePredicateExpr::Axis(order) | SpacePredicateExpr::Projection { axis: order, .. } => {
            blocked_axes.get(*order as usize).copied().unwrap_or(false)
        }
        SpacePredicateExpr::Unary { operand, .. } => predicate_references_axes(operand, blocked_axes),
        SpacePredicateExpr::Binary { lhs, rhs, .. } => {
            predicate_references_axes(lhs, blocked_axes) || predicate_references_axes(rhs, blocked_axes)
        }
        SpacePredicateExpr::InRange { value, start, end, .. } => {
            predicate_references_axes(value, blocked_axes)
                || predicate_references_axes(start, blocked_axes)
                || predicate_references_axes(end, blocked_axes)
        }
        SpacePredicateExpr::InList { value, elements, .. } => {
            predicate_references_axes(value, blocked_axes)
                || elements
                    .iter()
                    .any(|elem| predicate_references_axes(elem, blocked_axes))
        }
    }
}

/// Resolve a field path starting from a virtual point value.
/// Returns `Some(true)` only when the path reaches an ordinary scalar leaf.
fn field_path_reaches_ordinary_scalar(root: &VirtualAxisValue, path: &[Symbol]) -> bool {
    let mut current = root;
    for segment in path {
        match current {
            VirtualAxisValue::Nested { domain, fields } => {
                let Some(idx) = domain.axes.iter().position(|axis| axis.name == *segment) else {
                    return false;
                };
                let Some(next) = fields.get(idx) else {
                    return false;
                };
                current = next;
            }
            VirtualAxisValue::Scalar { .. } | VirtualAxisValue::MappingOrdinal { .. } => {
                return false;
            }
        }
    }
    matches!(current, VirtualAxisValue::Scalar { .. })
}

fn mapping_carrier_width(carrier: MappingCarrierWidth) -> radix_types::NumericWidth {
    match carrier {
        MappingCarrierWidth::U8 => radix_types::NumericWidth::U8,
        MappingCarrierWidth::U16 => radix_types::NumericWidth::U16,
        MappingCarrierWidth::U32 => radix_types::NumericWidth::U32,
        MappingCarrierWidth::U64 => radix_types::NumericWidth::U64,
    }
}

impl FunctionBuilder<'_> {
    fn mapping_carrier_mir_type(&self, carrier: MappingCarrierWidth) -> Option<MirType> {
        self.types
            .find_sized_numeric(Primitive::Int, mapping_carrier_width(carrier))
            .or_else(|| lane_word(self.types))
            .map(MirType::semantic)
    }

    fn bind_virtual_point_fields(
        &mut self,
        binding: DefId,
        domain: &SpaceDomainSpec,
        values: &[VirtualAxisValue],
    ) -> SavedVirtualFieldBindings {
        let mut saved = SavedVirtualFieldBindings { flat: Vec::new(), nested: Vec::new() };
        fn insert_recursive(
            flat: &mut FxHashMap<(DefId, Symbol), MirLocalId>,
            nested: &mut FxHashMap<(DefId, Vec<Symbol>), MirLocalId>,
            saved: &mut SavedVirtualFieldBindings,
            binding: DefId,
            prefix: &mut Vec<Symbol>,
            name: Symbol,
            value: &VirtualAxisValue,
        ) {
            match value {
                VirtualAxisValue::Scalar { local } => {
                    if prefix.is_empty() {
                        let key = (binding, name);
                        let prev = flat.insert(key, *local);
                        saved.flat.push((key, prev));
                    } else {
                        let mut path = prefix.clone();
                        path.push(name);
                        let key = (binding, path);
                        let prev = nested.insert(key.clone(), *local);
                        saved.nested.push((key, prev));
                    }
                }
                VirtualAxisValue::MappingOrdinal { .. } => {
                    // Mapping ordinals are retained in `VirtualAxisValue` until
                    // in-kernel mapping application / ordinal queries consume them.
                }
                VirtualAxisValue::Nested { domain: inner_domain, fields } => {
                    prefix.push(name);
                    for (inner_axis, inner_val) in inner_domain.axes.iter().zip(fields) {
                        insert_recursive(flat, nested, saved, binding, prefix, inner_axis.name, inner_val);
                    }
                    prefix.pop();
                }
            }
        }
        let mut prefix = Vec::new();
        for (axis, value) in domain.axes.iter().zip(values) {
            insert_recursive(
                &mut self.device.lane_point_fields,
                &mut self.device.lane_point_nested_fields,
                &mut saved,
                binding,
                &mut prefix,
                axis.name,
                value,
            );
        }
        saved
    }

    fn restore_virtual_point_fields(&mut self, saved: SavedVirtualFieldBindings) {
        for (key, prev) in saved.nested.into_iter().rev() {
            if let Some(local) = prev {
                self.device.lane_point_nested_fields.insert(key, local);
            } else {
                self.device.lane_point_nested_fields.remove(&key);
            }
        }
        for (key, prev) in saved.flat.into_iter().rev() {
            if let Some(local) = prev {
                self.device.lane_point_fields.insert(key, local);
            } else {
                self.device.lane_point_fields.remove(&key);
            }
        }
    }

    /// Resolve a virtual space specification into checked per-axis extent plans.
    ///
    /// Classifies every axis **before** short-circuiting on empty domains so an
    /// unrepresentable mapping digit (e.g. 224-bit `Topology`) is always rejected
    /// before dispatch even when paired with an empty axis.
    pub(in crate::lower) fn resolve_virtual_space_plan(
        &mut self,
        spec: &SpaceDomainSpec,
        span: Span,
        limit_issue: &str,
        operation: &str,
        max_capacity: u128,
        allow_symbolic: bool,
    ) -> Option<VirtualSpacePlan> {
        if spec.axes.is_empty() {
            self.errors
                .push(MirError::not_yet(span, "virtual space lane capacity"));
            return None;
        }
        let mut axes = Vec::with_capacity(spec.axes.len());
        let mut mapping_axes = vec![false; spec.axes.len()];
        let mut has_nested_or_mapping = false;
        let mut has_symbolic = false;
        let mut any_zero = false;
        let mut concrete_product: u128 = 1;
        let mut overflowed_product = false;

        for (index, axis) in spec.axes.iter().enumerate() {
            match &axis.domain {
                SpaceAxisDomain::Values(values) => {
                    let Some(len_i64) = i64::try_from(values.len()).ok() else {
                        self.errors
                            .push(MirError::not_yet(span, "virtual space axis extent"));
                        return None;
                    };
                    any_zero |= len_i64 == 0;
                    if let Some(next) = concrete_product.checked_mul(values.len() as u128) {
                        concrete_product = next;
                    } else {
                        overflowed_product = true;
                    }
                    axes.push(VirtualAxisExtentPlan::Concrete(len_i64));
                }
                SpaceAxisDomain::IntRange { start, end, inclusive, step } => {
                    if let (Some(lo), Some(hi)) = (start.as_i128(self.types), end.as_i128(self.types)) {
                        let Ok(count) = radix_types::space::compute_int_range_count(lo, hi, *inclusive, *step) else {
                            self.errors
                                .push(MirError::not_yet(span, "virtual space axis range"));
                            return None;
                        };
                        let Some(count_i64) = i64::try_from(count).ok() else {
                            self.errors
                                .push(MirError::not_yet(span, "virtual space axis extent"));
                            return None;
                        };
                        any_zero |= count_i64 == 0;
                        if let Some(next) = concrete_product.checked_mul(u128::from(count)) {
                            concrete_product = next;
                        } else {
                            overflowed_product = true;
                        }
                        axes.push(VirtualAxisExtentPlan::Concrete(count_i64));
                    } else if allow_symbolic
                        && *step == 1
                        && let Some(lo) = start.as_i128(self.types)
                        && let radix_types::SpaceAxisValue::SizeExpr(end_idx) = end
                        && let radix_types::IndexExpr::Param(name) = self.types.get_index(*end_idx)
                        && ((lo == 0 && !*inclusive) || (lo == 0 && *inclusive) || (lo == 1 && *inclusive))
                    {
                        has_symbolic = true;
                        axes.push(VirtualAxisExtentPlan::SymbolicParam {
                            name: *name,
                            start: lo,
                            inclusive_add_one: lo == 0 && *inclusive,
                        });
                    } else {
                        self.errors.push(MirError::not_yet(
                            span,
                            "virtual space lane requires a concrete or witness-backed rectangular domain",
                        ));
                        return None;
                    }
                }
                SpaceAxisDomain::Space(source_ref) => {
                    has_nested_or_mapping = true;
                    if radix_types::space_mapping::is_mapping_ref(source_ref, self.types) {
                        mapping_axes[index] = true;
                        let class = classify_mapping(source_ref, MappingSource::OrdinalTable, self.types);
                        match class {
                            MappingDeviceClass::BoundedOrdinalTable(layout) => {
                                if layout.cardinality > max_capacity {
                                    self.errors.push(MirError {
                                        message: format!(
                                            "{operation} on device grid requires mapping axis extent {}; limit is {max_capacity}",
                                            layout.cardinality
                                        ),
                                        issue: limit_issue.to_owned(),
                                        span,
                                        definition_span: None,
                                    });
                                    return None;
                                }
                                let Some(extent) = i64::try_from(layout.cardinality).ok() else {
                                    self.errors.push(MirError {
                                        message: format!(
                                            "{operation} on device grid requires mapping axis extent {}; limit is {}",
                                            layout.cardinality,
                                            i64::MAX
                                        ),
                                        issue: limit_issue.to_owned(),
                                        span,
                                        definition_span: None,
                                    });
                                    return None;
                                };
                                if let Some(next) = concrete_product.checked_mul(layout.cardinality) {
                                    concrete_product = next;
                                } else {
                                    overflowed_product = true;
                                }
                                axes.push(VirtualAxisExtentPlan::BoundedMapping { extent, carrier: layout.carrier });
                            }
                            MappingDeviceClass::Singleton { .. } => {
                                axes.push(VirtualAxisExtentPlan::SingletonMapping);
                            }
                            MappingDeviceClass::Empty { .. } => {
                                any_zero = true;
                                concrete_product = 0;
                                axes.push(VirtualAxisExtentPlan::Concrete(0));
                            }
                            other => {
                                let mut error = MirError::not_yet(span, "virtual space mapping axis");
                                error.message =
                                    format!("unsupported MIR lowering: virtual space mapping axis ({})", other.label());
                                self.errors.push(error);
                                return None;
                            }
                        }
                    } else {
                        let inner_spec = match self.types.resolve_space_ref_domain_readonly(source_ref) {
                            Ok(Some(inner)) if inner.type_param_names.is_empty() => inner,
                            Ok(Some(_)) => {
                                self.errors.push(MirError::not_yet(
                                    span,
                                    "symbolic nested virtual space axis requires concrete fixed layout",
                                ));
                                return None;
                            }
                            Ok(None) | Err(_) => {
                                self.errors.push(MirError::not_yet(
                                    span,
                                    "virtual space nested axis requires a concrete domain",
                                ));
                                return None;
                            }
                        };
                        let inner_descriptor = match SpaceLoweringDescriptor::from_spec(&inner_spec, self.types) {
                            Ok(desc) => desc,
                            Err(_) => {
                                self.errors.push(MirError::not_yet(
                                    span,
                                    "virtual space nested axis requires a concrete fixed layout",
                                ));
                                return None;
                            }
                        };
                        if !inner_descriptor.is_unconstrained
                            && inner_descriptor.capacity() > radix_types::EXACT_COUNT_BUDGET
                        {
                            self.errors.push(MirError::not_yet(
                                span,
                                "filtered nested virtual space axis exceeds exact count budget",
                            ));
                            return None;
                        }
                        if inner_descriptor.capacity() > i64::MAX as u128 {
                            self.errors.push(MirError::not_yet(
                                span,
                                "nested virtual space axis capacity exceeds host index range",
                            ));
                            return None;
                        }
                        let compact_len = match inner_descriptor.spec.cardinality(self.types) {
                            Ok(radix_types::SpaceCardinality::Exact(count)) => count,
                            _ => {
                                self.errors.push(MirError::not_yet(
                                    span,
                                    "nested virtual space axis requires an exact compact member count",
                                ));
                                return None;
                            }
                        };
                        let Some(extent) = compact_len.to_u128().and_then(|v| i64::try_from(v).ok()) else {
                            self.errors.push(MirError {
                                message: format!(
                                    "{operation} on device grid requires nested axis extent {compact_len}; limit is {max_capacity}"
                                ),
                                issue: limit_issue.to_owned(),
                                span,
                                definition_span: None,
                            });
                            return None;
                        };
                        any_zero |= extent == 0;
                        if let Some(next) = concrete_product.checked_mul(u128::from(extent as u64)) {
                            concrete_product = next;
                        } else {
                            overflowed_product = true;
                        }
                        axes.push(VirtualAxisExtentPlan::Concrete(extent));
                    }
                }
            }
        }

        if has_symbolic && has_nested_or_mapping {
            self.errors.push(MirError::not_yet(
                span,
                "virtual space lane nested and mapping axes require concrete fixed extents",
            ));
            return None;
        }
        if overflowed_product || (!any_zero && concrete_product > max_capacity) {
            let display_cap = spec
                .capacity(self.types)
                .ok()
                .flatten()
                .map(|c| c.to_string())
                .unwrap_or_else(|| {
                    if overflowed_product {
                        "> u128::MAX".to_owned()
                    } else {
                        concrete_product.to_string()
                    }
                });
            self.errors.push(MirError {
                message: format!(
                    "{operation} on device grid requires rectangular capacity {display_cap}; limit is {max_capacity}"
                ),
                issue: limit_issue.to_owned(),
                span,
                definition_span: None,
            });
            return None;
        }
        let has_mapping = mapping_axes.iter().any(|is_map| *is_map);
        let const_pred = spec.predicate.constant_bool(Some(self.types));
        if has_mapping && const_pred.is_none() && predicate_references_axes(&spec.predicate, &mapping_axes) {
            self.errors.push(MirError::not_yet(
                span,
                "virtual space predicate referencing mapping coordinate",
            ));
            return None;
        }
        // Resolve concrete `SizeExpr` leaves inside the spec predicate when the space
        // has no symbolic axes and no mapping axes (mirrors `SpaceLoweringDescriptor`).
        let resolved_spec = if !has_symbolic && !has_mapping {
            SpaceLoweringDescriptor::from_spec(spec, self.types)
                .map(|desc| desc.spec)
                .unwrap_or_else(|_| spec.clone())
        } else {
            spec.clone()
        };
        let const_pred = resolved_spec.predicate.constant_bool(Some(self.types));
        Some(VirtualSpacePlan {
            spec: resolved_spec,
            axes,
            is_empty: any_zero,
            is_constantly_false: const_pred == Some(false),
            requires_membership_guard: const_pred != Some(true),
        })
    }

    fn alloc_virtual_axis_slots(
        &mut self,
        domain: &SpaceDomainSpec,
        span: Span,
        depth: usize,
    ) -> Option<Vec<VirtualAxisValue>> {
        if depth >= MAX_NESTED_SPACE_DEPTH {
            self.errors
                .push(MirError::not_yet(span, "nested point axis depth limit"));
            return None;
        }
        let mut slots = Vec::with_capacity(domain.axes.len());
        for axis in &domain.axes {
            match &axis.domain {
                SpaceAxisDomain::Values(_) | SpaceAxisDomain::IntRange { .. } => {
                    let ty = MirType::semantic(axis.ty);
                    let local = self.next_local_id();
                    self.storage
                        .locals
                        .push(MirLocalDecl { id: local, name: None, ty, mutable: true, span });
                    slots.push(VirtualAxisValue::Scalar { local });
                }
                SpaceAxisDomain::Space(source_ref) => {
                    if radix_types::space_mapping::is_mapping_ref(source_ref, self.types) {
                        self.errors.push(MirError::not_yet(
                            span,
                            "mapping axis nested inside filtered inner virtual space",
                        ));
                        return None;
                    }
                    let Ok(Some(inner_spec)) = self.types.resolve_space_ref_domain_readonly(source_ref) else {
                        self.errors
                            .push(MirError::not_yet(span, "nested virtual space axis requires a concrete domain"));
                        return None;
                    };
                    let Ok(inner_desc) = SpaceLoweringDescriptor::from_spec(&inner_spec, self.types) else {
                        self.errors.push(MirError::not_yet(
                            span,
                            "nested virtual space axis requires a concrete fixed layout",
                        ));
                        return None;
                    };
                    let fields = self.alloc_virtual_axis_slots(&inner_desc.spec, span, depth + 1)?;
                    slots.push(VirtualAxisValue::Nested { domain: inner_desc.spec, fields });
                }
            }
        }
        Some(slots)
    }

    fn copy_virtual_axis_values(&mut self, dst: &VirtualAxisValue, src: &VirtualAxisValue, span: Span) -> Option<()> {
        match (dst, src) {
            (VirtualAxisValue::Scalar { local: dst_local }, VirtualAxisValue::Scalar { local: src_local })
            | (
                VirtualAxisValue::MappingOrdinal { local: dst_local, .. },
                VirtualAxisValue::MappingOrdinal { local: src_local, .. },
            ) => {
                let Some(ty) = self
                    .storage
                    .locals
                    .iter()
                    .find(|decl| decl.id == *dst_local)
                    .map(|decl| decl.ty)
                else {
                    self.errors
                        .push(MirError::not_yet(span, "missing destination virtual axis local"));
                    return None;
                };
                self.assign(
                    MirPlace::local(*dst_local),
                    MirOperand::Place(MirPlace::local(*src_local)),
                    ty,
                    span,
                );
                Some(())
            }
            (
                VirtualAxisValue::Nested { fields: dst_fields, .. },
                VirtualAxisValue::Nested { fields: src_fields, .. },
            ) => {
                if dst_fields.len() != src_fields.len() {
                    self.errors
                        .push(MirError::not_yet(span, "mismatched virtual axis shapes"));
                    return None;
                }
                for (d, s) in dst_fields.iter().zip(src_fields) {
                    self.copy_virtual_axis_values(d, s, span)?;
                }
                Some(())
            }
            _ => {
                self.errors
                    .push(MirError::not_yet(span, "mismatched virtual axis shapes"));
                None
            }
        }
    }

    fn lower_virtual_axis_value(
        &mut self,
        axis: &SpaceAxisSpec,
        position: MirOperand,
        position_ty: TypeId,
        plan: &VirtualAxisExtentPlan,
        span: Span,
        depth: usize,
    ) -> Option<VirtualAxisValue> {
        let int_id = self.types.primitive(Primitive::Int);
        let int_ty = MirType::semantic(int_id);
        match (&axis.domain, plan) {
            (SpaceAxisDomain::Space(_), VirtualAxisExtentPlan::BoundedMapping { carrier, .. }) => {
                let carrier_ty = self.mapping_carrier_mir_type(*carrier)?;
                let ordinal = self.convert_space_operand(position, position_ty, carrier_ty, span)?;
                let local = self.alloc_point_coord_local(carrier_ty, ordinal, span);
                Some(VirtualAxisValue::MappingOrdinal { local, carrier: *carrier })
            }
            (SpaceAxisDomain::Space(_), VirtualAxisExtentPlan::SingletonMapping) => {
                let carrier_ty = self.mapping_carrier_mir_type(MappingCarrierWidth::U8)?;
                let zero = self.convert_space_operand(
                    MirOperand::Constant(MirConstant::UInt(0)),
                    self.types.primitive(Primitive::Unsigned),
                    carrier_ty,
                    span,
                )?;
                let local = self.alloc_point_coord_local(carrier_ty, zero, span);
                Some(VirtualAxisValue::MappingOrdinal { local, carrier: MappingCarrierWidth::U8 })
            }
            (SpaceAxisDomain::Space(source_ref), VirtualAxisExtentPlan::Concrete(_)) => {
                if depth >= MAX_NESTED_SPACE_DEPTH {
                    self.errors
                        .push(MirError::not_yet(span, "nested point axis depth limit"));
                    return None;
                }
                let Ok(Some(inner_spec)) = self.types.resolve_space_ref_domain_readonly(source_ref) else {
                    self.errors
                        .push(MirError::not_yet(span, "nested virtual space axis requires a concrete domain"));
                    return None;
                };
                let Ok(inner_descriptor) = SpaceLoweringDescriptor::from_spec(&inner_spec, self.types) else {
                    self.errors.push(MirError::not_yet(
                        span,
                        "nested virtual space axis requires a concrete fixed layout",
                    ));
                    return None;
                };
                self.emit_space_axis_uniqueness_checks(&inner_descriptor.spec.axes, span)?;
                let inner_pos = self.convert_space_operand(position, position_ty, int_ty, span)?;
                if inner_descriptor.is_unconstrained {
                    let fields =
                        self.decode_unconstrained_inner_axes(&inner_descriptor, inner_pos, int_id, span, depth + 1)?;
                    return Some(VirtualAxisValue::Nested { domain: inner_descriptor.spec, fields });
                }
                // Filtered inner domain (Ruling 3): map compact ordinal `inner_pos` directly to
                // its original dense position inside `inner_descriptor` without emitting any
                // input-population buffer. For bounded filtered domains (<= 256 admitted members
                // within a 4,096-position scan budget), emit an acyclic decision tree so KIR
                // term and predicate helpers (which require loop-free CFGs) admit and fuse
                // filtered nested reductions directly.
                if inner_descriptor.capacity() > radix_types::EXACT_COUNT_BUDGET {
                    self.errors.push(MirError::not_yet(
                        span,
                        "filtered nested virtual space axis exceeds exact count budget",
                    ));
                    return None;
                }
                const ACYCLIC_FILTERED_SCAN_BUDGET: u128 = 4_096;
                const ACYCLIC_FILTERED_MEMBER_LIMIT: usize = 256;
                if inner_descriptor.capacity() <= ACYCLIC_FILTERED_SCAN_BUDGET {
                    let mut members = Vec::new();
                    let mut compact_ok = true;
                    for pos in 0..inner_descriptor.capacity() {
                        match inner_descriptor.decode_dense_position(radix_types::DensePosition(pos)) {
                            Ok(decoded) if decoded.is_member => {
                                if members.len() >= ACYCLIC_FILTERED_MEMBER_LIMIT {
                                    compact_ok = false;
                                    break;
                                }
                                let Ok(pos_i64) = i64::try_from(pos) else {
                                    compact_ok = false;
                                    break;
                                };
                                members.push(pos_i64);
                            }
                            Ok(_) => {}
                            Err(_) => {
                                compact_ok = false;
                                break;
                            }
                        }
                    }
                    if compact_ok {
                        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
                        let dense = self.next_local_id();
                        self.storage.locals.push(MirLocalDecl {
                            id: dense,
                            name: None,
                            ty: int_ty,
                            mutable: true,
                            span,
                        });
                        if members.is_empty() {
                            self.assign(
                                MirPlace::local(dense),
                                MirOperand::Constant(MirConstant::Int(0)),
                                int_ty,
                                span,
                            );
                        } else {
                            self.emit_acyclic_compact_lookup(
                                dense,
                                &inner_pos,
                                &members,
                                0,
                                members.len(),
                                int_ty,
                                bool_ty,
                                span,
                            );
                        }
                        let fields = self.decode_unconstrained_inner_axes(
                            &inner_descriptor,
                            MirOperand::Place(MirPlace::local(dense)),
                            int_id,
                            span,
                            depth + 1,
                        )?;
                        return Some(VirtualAxisValue::Nested { domain: inner_descriptor.spec, fields });
                    }
                }
                let cap_i64 = i64::try_from(inner_descriptor.capacity()).ok()?;
                let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
                let result_fields = self.alloc_virtual_axis_slots(&inner_descriptor.spec, span, depth + 1)?;
                let dense = self.next_local_id();
                self.storage
                    .locals
                    .push(MirLocalDecl { id: dense, name: None, ty: int_ty, mutable: true, span });
                self.assign(MirPlace::local(dense), MirOperand::Constant(MirConstant::Int(0)), int_ty, span);
                let remaining = self.next_local_id();
                self.storage
                    .locals
                    .push(MirLocalDecl { id: remaining, name: None, ty: int_ty, mutable: true, span });
                self.assign(MirPlace::local(remaining), inner_pos, int_ty, span);

                let condition = self.fresh_block(span);
                let decode = self.fresh_block(span);
                let admitted = self.fresh_block(span);
                let count_down = self.fresh_block(span);
                let advance = self.fresh_block(span);
                let found = self.fresh_block(span);
                let trap = self.fresh_block(span);
                let done = self.fresh_block(span);

                self.terminate_current(MirTerminatorKind::Goto(condition), span);
                self.switch_to(condition);
                let live = self.binary_temp(
                    MirBinOp::Lt,
                    MirOperand::Place(MirPlace::local(dense)),
                    MirOperand::Constant(MirConstant::Int(cap_i64)),
                    bool_ty,
                    span,
                );
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: live, then_block: decode, else_block: trap },
                    span,
                );
                self.switch_to(trap);
                self.emit_space_trap(self.context.diagnostics.point_membership_failed, span);
                self.terminate_current(MirTerminatorKind::Unreachable, span);

                self.switch_to(decode);
                let candidate_fields = self.decode_unconstrained_inner_axes(
                    &inner_descriptor,
                    MirOperand::Place(MirPlace::local(dense)),
                    int_id,
                    span,
                    depth + 1,
                )?;
                let member = self.lower_space_predicate_bool_virtual(
                    &inner_descriptor.spec.predicate,
                    &inner_descriptor.spec,
                    &candidate_fields,
                    span,
                )?;
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: member, then_block: admitted, else_block: advance },
                    span,
                );
                self.switch_to(admitted);
                let is_target = self.binary_temp(
                    MirBinOp::Eq,
                    MirOperand::Place(MirPlace::local(remaining)),
                    MirOperand::Constant(MirConstant::Int(0)),
                    bool_ty,
                    span,
                );
                self.terminate_current(
                    MirTerminatorKind::Branch { condition: is_target, then_block: found, else_block: count_down },
                    span,
                );
                self.switch_to(found);
                for (dst, src) in result_fields.iter().zip(&candidate_fields) {
                    self.copy_virtual_axis_values(dst, src, span)?;
                }
                self.terminate_current(MirTerminatorKind::Goto(done), span);
                self.switch_to(count_down);
                let dec = self.binary_temp(
                    MirBinOp::Sub,
                    MirOperand::Place(MirPlace::local(remaining)),
                    MirOperand::Constant(MirConstant::Int(1)),
                    int_ty,
                    span,
                );
                self.assign(MirPlace::local(remaining), dec, int_ty, span);
                self.terminate_current(MirTerminatorKind::Goto(advance), span);
                self.switch_to(advance);
                let inc = self.binary_temp(
                    MirBinOp::Add,
                    MirOperand::Place(MirPlace::local(dense)),
                    MirOperand::Constant(MirConstant::Int(1)),
                    int_ty,
                    span,
                );
                self.assign(MirPlace::local(dense), inc, int_ty, span);
                self.terminate_current(MirTerminatorKind::Goto(condition), span);

                self.switch_to(done);
                Some(VirtualAxisValue::Nested { domain: inner_descriptor.spec, fields: result_fields })
            }
            (_, VirtualAxisExtentPlan::Concrete(extent)) => {
                let value = self.lower_virtual_axis_at(axis, position, *extent, span)?;
                let local = self.alloc_point_coord_local(MirType::semantic(axis.ty), value, span);
                Some(VirtualAxisValue::Scalar { local })
            }
            (_, VirtualAxisExtentPlan::SymbolicParam { start, .. }) => {
                let raw = if *start == 0 {
                    position
                } else {
                    self.binary_temp(
                        MirBinOp::Add,
                        position,
                        MirOperand::Constant(MirConstant::Int(i64::try_from(*start).ok()?)),
                        MirType::semantic(position_ty),
                        span,
                    )
                };
                let value = self.convert_space_operand(raw, position_ty, MirType::semantic(axis.ty), span)?;
                let local = self.alloc_point_coord_local(MirType::semantic(axis.ty), value, span);
                Some(VirtualAxisValue::Scalar { local })
            }
            _ => {
                self.errors
                    .push(MirError::not_yet(span, "virtual space axis plan does not match axis domain"));
                None
            }
        }
    }

    fn decode_unconstrained_inner_axes(
        &mut self,
        inner: &SpaceLoweringDescriptor,
        dense_pos: MirOperand,
        pos_ty: TypeId,
        span: Span,
        depth: usize,
    ) -> Option<Vec<VirtualAxisValue>> {
        let pos_mir = MirType::semantic(pos_ty);
        let rank = inner.rank();
        let mut inner_positions = vec![dense_pos.clone(); rank];
        let mut remaining = dense_pos;
        for axis_idx in (1..rank).rev() {
            let extent_i64 = i64::try_from(inner.extents()[axis_idx]).ok()?;
            let extent_op = MirOperand::Constant(MirConstant::Int(extent_i64));
            inner_positions[axis_idx] =
                self.binary_temp(MirBinOp::Mod, remaining.clone(), extent_op.clone(), pos_mir, span);
            remaining = self.binary_temp(MirBinOp::Div, remaining, extent_op, pos_mir, span);
        }
        if rank > 0 {
            inner_positions[0] = remaining;
        }
        let mut fields = Vec::with_capacity(rank);
        for ((axis, &extent), pos) in inner
            .spec
            .axes
            .iter()
            .zip(inner.extents())
            .zip(inner_positions)
        {
            let extent_i64 = i64::try_from(extent).ok()?;
            let axis_plan = VirtualAxisExtentPlan::Concrete(extent_i64);
            let field = self.lower_virtual_axis_value(axis, pos, pos_ty, &axis_plan, span, depth)?;
            fields.push(field);
        }
        Some(fields)
    }

    #[expect(clippy::too_many_arguments, reason = "recursive balanced branch builder")]
    fn emit_acyclic_compact_lookup(
        &mut self,
        dense: MirLocalId,
        compact_pos: &MirOperand,
        members: &[i64],
        lo: usize,
        hi: usize,
        int_ty: MirType,
        bool_ty: MirType,
        span: Span,
    ) {
        if hi - lo <= 1 {
            self.assign(
                MirPlace::local(dense),
                MirOperand::Constant(MirConstant::Int(members[lo])),
                int_ty,
                span,
            );
            return;
        }
        let mid = lo + (hi - lo) / 2;
        let cond = self.binary_temp(
            MirBinOp::Lt,
            compact_pos.clone(),
            MirOperand::Constant(MirConstant::Int(mid as i64)),
            bool_ty,
            span,
        );
        let left_block = self.fresh_block(span);
        let right_block = self.fresh_block(span);
        let join_block = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: cond, then_block: left_block, else_block: right_block },
            span,
        );
        self.switch_to(left_block);
        self.emit_acyclic_compact_lookup(dense, compact_pos, members, lo, mid, int_ty, bool_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(join_block), span);
        self.switch_to(right_block);
        self.emit_acyclic_compact_lookup(dense, compact_pos, members, mid, hi, int_ty, bool_ty, span);
        self.terminate_current(MirTerminatorKind::Goto(join_block), span);
        self.switch_to(join_block);
    }

    fn bind_virtual_named_axes(
        &mut self,
        named_axes: &[(DefId, Symbol, usize, TypeId)],
        values: &[VirtualAxisValue],
        span: Span,
    ) -> Option<Vec<(DefId, Option<LocalBinding>)>> {
        let mut saved = Vec::with_capacity(named_axes.len());
        for &(def_id, _, axis_index, axis_ty) in named_axes {
            let Some(VirtualAxisValue::Scalar { local }) = values.get(axis_index) else {
                self.restore_virtual_named_axes(saved);
                self.errors.push(MirError::not_yet(
                    span,
                    "virtual reduction named axis requires an ordinary scalar axis",
                ));
                return None;
            };
            let prev = self
                .bindings
                .insert(def_id, LocalBinding { local: *local, ty: MirType::semantic(axis_ty) });
            saved.push((def_id, prev));
        }
        Some(saved)
    }

    fn restore_virtual_named_axes(&mut self, saved: Vec<(DefId, Option<LocalBinding>)>) {
        for (def_id, prev) in saved.into_iter().rev() {
            if let Some(binding) = prev {
                self.bindings.insert(def_id, binding);
            } else {
                self.bindings.remove(&def_id);
            }
        }
    }

    /// Emit a helper that computes space membership from row-major coordinates.
    pub(in crate::lower) fn virtual_reduction_predicate_helper(
        &mut self,
        plan: &VirtualSpacePlan,
        named_axes: &[(DefId, Symbol, usize, TypeId)],
        filter: Option<&HirExpression>,
        binding: DefId,
        coordinates: &[(DefId, Symbol)],
        prelude: Option<&[HirStatement]>,
        span: Span,
    ) -> Option<(MirFunctionId, Vec<MirOperand>)> {
        let mut excluded = FxHashSet::default();
        excluded.insert(binding);
        excluded.extend(coordinates.iter().map(|(id, _)| *id));
        excluded.extend(named_axes.iter().map(|(id, _, _, _)| *id));
        if let Some(prelude) = prelude {
            for statement in prelude {
                if let HirStatementKind::Local(local) = &statement.kind {
                    excluded.insert(local.def_id);
                }
            }
        }
        let captures = filter.map_or_else(Vec::new, |filter| self.collect_expression_captures(excluded, filter));
        if captures
            .iter()
            .any(|capture| capture.mode == MirCaptureMode::Shared)
        {
            self.errors
                .push(MirError::not_yet(span, "virtual reduction filter captures shared state"));
            return None;
        }
        let ordinal = u32::try_from(self.synthetics.functions.len())
            .ok()?
            .checked_add(1)?;
        let id = MirFunctionId(self.signature.parent_function_id.0.checked_add(ordinal)?);
        let mut nested = FunctionBuilder::for_function(
            self.types,
            None,
            Self::clone_context(&self.context),
            id,
            self.device.role,
            None,
        );
        let integer = MirType::semantic(self.types.primitive(Primitive::Int));
        for capture in &captures {
            nested.add_param(
                capture.source,
                capture.name,
                capture.ty.semantic_id(),
                HirParamMode::Owned,
                span,
            );
        }
        let coordinate_start = nested.storage.params.len();
        for (def, name) in coordinates {
            nested.add_param(*def, *name, integer.semantic_id(), HirParamMode::Owned, span);
        }
        for _ in coordinates.len()..=plan.rank() {
            let local = nested.next_local_id();
            nested
                .storage
                .params
                .push(MirParam { local, name: None, ty: integer, mode: MirParamMode::Owned, span });
            nested
                .storage
                .locals
                .push(MirLocalDecl { id: local, name: None, ty: integer, mutable: false, span });
        }
        let entry = nested.fresh_block(span);
        nested.switch_to(entry);
        nested.emit_space_axis_uniqueness_checks(&plan.spec.axes, span)?;
        let mut axis_values = Vec::with_capacity(plan.rank());
        for (index, (axis, axis_plan)) in plan.spec.axes.iter().zip(&plan.axes).enumerate() {
            let position = MirOperand::Place(MirPlace::local(nested.storage.params[coordinate_start + index].local));
            let value = nested.lower_virtual_axis_value(axis, position, integer.semantic_id(), axis_plan, span, 0)?;
            axis_values.push(value);
        }
        let member = if plan.requires_membership_guard {
            nested.lower_space_predicate_bool_virtual(&plan.spec.predicate, &plan.spec, &axis_values, span)?
        } else {
            MirOperand::Constant(MirConstant::Bool(true))
        };
        if let Some(filter) = filter {
            let admitted = nested.fresh_block(span);
            let excluded = nested.fresh_block(span);
            nested.terminate_current(
                MirTerminatorKind::Branch { condition: member, then_block: admitted, else_block: excluded },
                span,
            );
            nested.switch_to(excluded);
            nested.terminate_current(
                MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Bool(false)))),
                span,
            );
            nested.switch_to(admitted);
            let saved = nested.bind_virtual_point_fields(binding, &plan.spec, &axis_values);
            let Some(saved_named) = nested.bind_virtual_named_axes(named_axes, &axis_values, span) else {
                nested.restore_virtual_point_fields(saved);
                self.errors.extend(nested.errors);
                return None;
            };
            if let Some(prelude) = prelude {
                for statement in prelude {
                    nested.visit_stmt(statement);
                }
            }
            let filtered = nested.lower_expr_value(filter);
            nested.restore_virtual_named_axes(saved_named);
            nested.restore_virtual_point_fields(saved);
            let filtered = filtered?;
            nested.terminate_open_current(MirTerminatorKind::Return(Some(filtered)), span);
        } else {
            nested.terminate_open_current(MirTerminatorKind::Return(Some(member)), span);
        }
        let blocks = nested.finish_blocks();
        if !nested.errors.is_empty() {
            self.errors.extend(nested.errors);
            return None;
        }
        self.synthetics.functions.push(MirFunction {
            id,
            source: None,
            name: None,
            params: nested.storage.params,
            locals: nested.storage.locals,
            temps: nested.temps,
            blocks,
            return_ty: MirType::semantic(self.types.primitive(Primitive::Bool)),
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        });
        self.synthetics.device_metadata.insert(
            id,
            MirDeviceFunctionMetadata {
                identity: MirSyntheticFunctionIdentity { parent: self.signature.parent_function_id, ordinal },
                role: MirDeviceRole::Kernel,
                shader_stage: MirKernelShaderStage::Compute,
                visibility: MirFunctionVisibility::Private,
                origin: MirFunctionOrigin::SyntheticKernelClosure,
                lane_domain_local: None,
                lane_domain_field: None,
                lane_region_mode: Default::default(),
                group_outer_axes: None,
                refused_backends: radix_mir::device::MirRefusedBackends::default(),
                width_refusal: None,
                tier: radix_mir::device::KernelTier::Default,
                prelaunch: None,
                symbol_suffix: None,
                hidden_size_start: None,
            },
        );
        let args = captures
            .iter()
            .map(|capture| MirOperand::Place(capture.source_place.clone()))
            .collect();
        Some((id, args))
    }

    /// Lower a reduction term using scalar virtual-axis locals in place of a point aggregate.
    pub(in crate::lower) fn lower_virtual_reduction_term(
        &mut self,
        body: &HirBlock,
        plan: &VirtualSpacePlan,
        named_axes: &[(DefId, Symbol, usize, TypeId)],
        binding: DefId,
        coordinates: &[MirLocalId],
    ) -> Option<Vec<MirBlock>> {
        let captures = radix_hir::capture::CaptureFacts::for_block(body);
        self.lazy_cursor_bindings = super::control::lazy_cursor_bindings(body, &captures.captured);
        self.closures.shared_bindings = captures.shared;
        let entry = self.fresh_block(body.span);
        self.switch_to(entry);
        self.emit_function_entry_shape_check(body.span);
        self.emit_copy_param_entries();
        self.materialize_referenced_top_level_consts(body);
        self.emit_space_axis_uniqueness_checks(&plan.spec.axes, body.span)?;
        let mut axis_values = Vec::with_capacity(plan.rank());
        for ((axis, axis_plan), coordinate) in plan.spec.axes.iter().zip(&plan.axes).zip(coordinates) {
            let pos_ty = self
                .storage
                .locals
                .iter()
                .find(|decl| decl.id == *coordinate)
                .map(|decl| decl.ty.semantic_id())
                .unwrap_or_else(|| self.types.primitive(Primitive::Int));
            let value = self.lower_virtual_axis_value(
                axis,
                MirOperand::Place(MirPlace::local(*coordinate)),
                pos_ty,
                axis_plan,
                body.span,
                0,
            )?;
            axis_values.push(value);
        }
        let saved = self.bind_virtual_point_fields(binding, &plan.spec, &axis_values);
        let Some(saved_named) = self.bind_virtual_named_axes(named_axes, &axis_values, body.span) else {
            self.restore_virtual_point_fields(saved);
            return None;
        };
        self.visit_block(body);
        self.restore_virtual_named_axes(saved_named);
        self.restore_virtual_point_fields(saved);
        self.terminate_open_current(MirTerminatorKind::Return(None), body.span);
        Some(self.finish_blocks())
    }

    pub(super) fn lower_virtual_space_lane(
        &mut self,
        coordinates: &[(DefId, Symbol)],
        binding: DefId,
        iter: &HirExpression,
        body: &HirBlock,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let Type::Space(space) = self.normalized_type(iter.ty?).clone() else {
            return None;
        };
        let spec = match Self::resolve_loop_space_spec(iter, space, self.types) {
            Ok(Some(spec)) => spec,
            Ok(None) => {
                self.errors.push(MirError::not_yet(
                    iter.span,
                    "virtual space lane requires a concrete or witness-backed rectangular domain",
                ));
                return None;
            }
            Err(_) => {
                self.errors
                    .push(MirError::not_yet(iter.span, "virtual space lane specialization failed"));
                return None;
            }
        };
        let plan = self.resolve_virtual_space_plan(
            &spec,
            iter.span,
            "space_lane_device_grid_limit",
            "space lane traversal",
            u128::from(u32::MAX),
            true,
        )?;
        if !coordinates.is_empty() && coordinates.len() != plan.rank() {
            self.errors
                .push(MirError::not_yet(iter.span, "virtual space lane coordinate rank"));
            return None;
        }
        let region = self.device.lane?;
        if region.mode != radix_hir::HirFilumMode::Lane {
            self.errors
                .push(MirError::not_yet(iter.span, "virtual space group traversal"));
            return None;
        }
        self.device.lane.as_mut()?.head_product = true;
        let span = expr.span;
        let word = MirType::semantic(lane_word(self.types)?);
        let integer = MirType::semantic(self.types.primitive(Primitive::Int));
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        let mut ext_operands = Vec::with_capacity(plan.axes.len());
        for axis_plan in &plan.axes {
            match axis_plan {
                VirtualAxisExtentPlan::Concrete(extent) | VirtualAxisExtentPlan::BoundedMapping { extent, .. } => {
                    ext_operands.push(MirOperand::Constant(MirConstant::Int(*extent)));
                }
                VirtualAxisExtentPlan::SingletonMapping => {
                    ext_operands.push(MirOperand::Constant(MirConstant::Int(1)));
                }
                VirtualAxisExtentPlan::SymbolicParam { name, inclusive_add_one, .. } => {
                    let Some(extent) = self.product_size_extent_with_offset(*name, *inclusive_add_one, word, span)
                    else {
                        self.errors.push(MirError::not_yet(
                            iter.span,
                            "symbolic space lane extent requires a matching tensor shape witness",
                        ));
                        return None;
                    };
                    ext_operands.push(extent);
                }
            }
        }
        let lane = MirOperand::Place(MirPlace::local(region.lane));
        let mut total = ext_operands[0].clone();
        for extent in &ext_operands[1..] {
            total = self.binary_temp(MirBinOp::Mul, total, extent.clone(), word, span);
        }
        let active = self.binary_temp(MirBinOp::Lt, lane.clone(), total, boolean, span);
        let entry = self.fresh_block(span);
        let exit = self.fresh_block(span);
        let done = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: active, then_block: entry, else_block: exit },
            span,
        );
        self.switch_to(exit);
        self.terminate_current(MirTerminatorKind::Return(None), span);
        self.switch_to(entry);
        if plan.is_empty || plan.is_constantly_false {
            self.terminate_current(MirTerminatorKind::Return(None), span);
            self.switch_to(done);
            return Some(MirOperand::Constant(MirConstant::Unit));
        }
        let mut positions = vec![lane.clone(); ext_operands.len()];
        let mut remaining = lane;
        for axis in (1..ext_operands.len()).rev() {
            let extent = &ext_operands[axis];
            positions[axis] = self.binary_temp(MirBinOp::Mod, remaining.clone(), extent.clone(), word, span);
            remaining = self.binary_temp(MirBinOp::Div, remaining, extent.clone(), word, span);
        }
        positions[0] = remaining;
        let start = self.next_local_id();
        for (index, &(def, name)) in coordinates.iter().enumerate() {
            self.bind_head_value((def, name), integer, positions[index].clone(), span);
        }
        self.device.lane.as_mut()?.coordinate_locals = Some((start, self.next_local_id()));
        self.emit_space_axis_uniqueness_checks(&plan.spec.axes, span)?;
        let mut axis_values = Vec::with_capacity(plan.axes.len());
        for ((axis, axis_plan), position) in plan.spec.axes.iter().zip(&plan.axes).zip(&positions) {
            let value =
                self.lower_virtual_axis_value(axis, position.clone(), word.semantic_id(), axis_plan, span, 0)?;
            axis_values.push(value);
        }
        if plan.requires_membership_guard {
            let member =
                self.lower_space_predicate_bool_virtual(&plan.spec.predicate, &plan.spec, &axis_values, span)?;
            let admitted = self.fresh_block(span);
            let excluded = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: member, then_block: admitted, else_block: excluded },
                span,
            );
            self.switch_to(excluded);
            self.terminate_current(MirTerminatorKind::Return(None), span);
            self.switch_to(admitted);
        }
        let root_value = VirtualAxisValue::Nested { domain: plan.spec.clone(), fields: axis_values.clone() };
        let mut point_roots: FxHashMap<DefId, &VirtualAxisValue> = FxHashMap::default();
        point_roots.insert(binding, &root_value);
        let mut saved_scopes = Vec::new();
        let (prelude, guard, filter) = super::control::loop_guards(expr);
        for statement in body.statements.get(..prelude)? {
            let HirStatementKind::Local(local) = &statement.kind else {
                self.errors
                    .push(MirError::not_yet(statement.span, "virtual space point binding"));
                return None;
            };
            let Some(HirExpression { kind: HirExpressionKind::Field(subject, field), .. }) = &local.init else {
                self.errors
                    .push(MirError::not_yet(statement.span, "virtual space point binding"));
                return None;
            };
            if !matches!(subject.kind, HirExpressionKind::Path(id) if id == binding) {
                self.errors
                    .push(MirError::not_yet(statement.span, "virtual space point binding"));
                return None;
            }
            let axis_index = plan.spec.axes.iter().position(|axis| axis.name == *field)?;
            let axis_val = &axis_values[axis_index];
            match axis_val {
                VirtualAxisValue::Scalar { local: src_local } => {
                    self.bind_head_value(
                        (local.def_id, local.name),
                        MirType::semantic(local.ty?),
                        MirOperand::Place(MirPlace::local(*src_local)),
                        statement.span,
                    );
                }
                VirtualAxisValue::Nested { domain: inner_domain, fields: inner_fields } => {
                    saved_scopes.push(self.bind_virtual_point_fields(local.def_id, inner_domain, inner_fields));
                    point_roots.insert(local.def_id, axis_val);
                }
                VirtualAxisValue::MappingOrdinal { .. } => {
                    // Retain the mapping root in `point_roots` so unused destructured
                    // bindings (`let [rule, board]`) pass while whole-point escapes refuse.
                    point_roots.insert(local.def_id, axis_val);
                }
            }
        }
        let mut remainder = body.clone();
        remainder.statements.drain(..prelude);
        struct PointUse<'a> {
            roots: &'a FxHashMap<DefId, &'a VirtualAxisValue>,
            found: bool,
        }
        impl radix_hir::visit::HirVisitor for PointUse<'_> {
            fn visit_expr(&mut self, expr: &HirExpression) {
                if self.found {
                    return;
                }
                if let HirExpressionKind::Field(inner, name) = &expr.kind {
                    let mut path = vec![*name];
                    let mut cursor = inner.as_ref();
                    while let HirExpressionKind::Field(next, field) = &cursor.kind {
                        path.push(*field);
                        cursor = next.as_ref();
                    }
                    if let HirExpressionKind::Path(id) = cursor.kind
                        && let Some(root) = self.roots.get(&id)
                    {
                        path.reverse();
                        if field_path_reaches_ordinary_scalar(root, &path) {
                            return;
                        }
                        self.found = true;
                        return;
                    }
                }
                if let HirExpressionKind::MethodCall(subject, _, _, args, _) = &expr.kind
                    && args.is_empty()
                    && let HirExpressionKind::Path(id) = subject.kind
                    && let Some(root) = self.roots.get(&id)
                    && matches!(root, VirtualAxisValue::Nested { .. })
                {
                    return;
                }
                if let HirExpressionKind::Path(id) = expr.kind
                    && self.roots.contains_key(&id)
                {
                    self.found = true;
                    return;
                }
                radix_hir::visit::walk_expr(self, expr);
            }
        }
        use radix_hir::visit::HirVisitor as _;
        let mut point_use = PointUse { roots: &point_roots, found: false };
        point_use.visit_block(&remainder);
        if let Some(guard) = guard {
            point_use.visit_expr(&guard.cond);
        }
        if let Some(filter) = filter {
            point_use.visit_expr(filter);
        }
        if point_use.found {
            for saved in saved_scopes.into_iter().rev() {
                self.restore_virtual_point_fields(saved);
            }
            self.errors
                .push(MirError::not_yet(expr.span, "virtual space point binder"));
            return None;
        }
        let saved_root = self.bind_virtual_point_fields(binding, &plan.spec, &axis_values);
        let filum = radix_codegen_shared::lane_region::iteration_thread(expr);
        let lowered = self.with_lane_owner(filum, expr.id, |builder, target_id| {
            builder
                .with_breakable(Some(done), done, None, target_id, |builder| {
                    if matches!(target_id, Some(radix_hir::ControlTargetId::Lane(_)))
                        && let Some(frame) = builder.scopes.breakables.last_mut()
                    {
                        frame.lane_exit = Some(done);
                    }
                    builder.lower_guarded_loop_body(&remainder, 0, guard, filter)
                })
                .0
        });
        self.restore_virtual_point_fields(saved_root);
        for saved in saved_scopes.into_iter().rev() {
            self.restore_virtual_point_fields(saved);
        }
        lowered?;
        self.terminate_open_current(MirTerminatorKind::Goto(done), span);
        self.switch_to(done);
        Some(MirOperand::Constant(MirConstant::Unit))
    }

    pub(in crate::lower) fn lower_virtual_axis_at(
        &mut self,
        axis: &SpaceAxisSpec,
        position: MirOperand,
        extent: i64,
        span: Span,
    ) -> Option<MirOperand> {
        let SpaceAxisDomain::Values(values) = &axis.domain else {
            return self.lower_space_axis_at(axis, position, extent, span);
        };
        let (last, prefix) = values.split_last()?;
        let ty = MirType::semantic(axis.ty);
        let result = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: result, name: None, ty, mutable: true, span });
        let join = self.fresh_block(span);
        let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
        for (index, value) in prefix.iter().enumerate() {
            let matches = self.binary_temp(
                MirBinOp::Eq,
                position.clone(),
                MirOperand::Constant(MirConstant::Int(i64::try_from(index).ok()?)),
                boolean,
                span,
            );
            let found = self.fresh_block(span);
            let next = self.fresh_block(span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: matches, then_block: found, else_block: next },
                span,
            );
            self.switch_to(found);
            let value = self.space_axis_value_operand(value, axis.ty, span)?;
            self.assign(MirPlace::local(result), value, ty, span);
            self.terminate_current(MirTerminatorKind::Goto(join), span);
            self.switch_to(next);
        }
        let value = self.space_axis_value_operand(last, axis.ty, span)?;
        self.assign(MirPlace::local(result), value, ty, span);
        self.terminate_current(MirTerminatorKind::Goto(join), span);
        self.switch_to(join);
        Some(MirOperand::Place(MirPlace::local(result)))
    }
}
