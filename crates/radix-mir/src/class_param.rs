//! Field-usage analysis for flattened `class` (`Type::Struct`) kernel parameters.
//!
//! Computes, in declaration order, which fields of each class parameter a kernel body reads or
//! writes, separating tensor fields (bound as per-field storage buffers) from uniform scalar/vector
//! fields (packed into uniform bytes). Fields never referenced in the body are excluded so dead-field
//! stripping omits unused buffers and uniform bytes consistently across gate, ABI, KIR lowering, and
//! host dispatch.

use crate::struct_layout::is_tensor_field_type;
use crate::visit::MirVisitor;
use crate::{
    MirFunction, MirIntrinsic, MirLocalId, MirOperand, MirParamMode, MirPlace, MirPlaceBase,
    MirProjection, MirStatement, MirStatementKind, MirTempId, MirType, MirValidationContext,
    MirValueKind,
};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_types::{MirCollectionOp, Type};

/// One live `tensor` field of a flattened class kernel parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClassTensorFieldUse {
    /// Declared field symbol inside the owning `class`.
    pub field: Symbol,
    /// Declared semantic field type in the function's `MirValidationContext`.
    pub ty: MirType,
    /// Whether the field declaration carries `mut`/`varia`.
    pub declared_mutable: bool,
    /// Whether this kernel parameter permits element writes to this tensor field (`MutRef` param
    /// plus `mut`/`varia` field declaration).
    pub writable: bool,
    /// Whether the kernel body writes through an indexed projection on this tensor field.
    pub written_in_body: bool,
}

/// Live-field summary for one nominal `class` (`Type::Struct`) kernel parameter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassParamUse {
    /// Function parameter local ID.
    pub param_local: MirLocalId,
    /// Nominal struct definition ID after peeling aliases.
    pub struct_def: DefId,
    /// Parameter passing mode (`MutRef`, `Owned`, etc.).
    pub param_mode: MirParamMode,
    /// Fields read or written anywhere in the function body.
    pub used_fields: FxHashSet<Symbol>,
    /// Fields whose elements or cells appear on an assignment/call write target.
    pub written_fields: FxHashSet<Symbol>,
    /// Conservative fallback: set when the whole parameter escapes to an opaque place or copy,
    /// forcing all declared fields to be treated as live.
    pub whole_used: bool,
    /// Declaration-ordered live non-tensor fields (scalars, vectors, bounded arrays, nested records).
    pub uniform_fields: Vec<Symbol>,
    /// Declaration-ordered live tensor fields.
    pub tensor_fields: Vec<ClassTensorFieldUse>,
}

impl ClassParamUse {
    /// Find the live tensor-field entry for `field`, if present.
    #[must_use]
    pub fn tensor_field(&self, field: Symbol) -> Option<&ClassTensorFieldUse> {
        self.tensor_fields.iter().find(|entry| entry.field == field)
    }
}

/// Resolve the nominal `DefId` of `ty` after following any `Type::Alias` chain.
#[must_use]
pub fn struct_def_of_type(ty: MirType, validation: &MirValidationContext<'_>) -> Option<DefId> {
    let types = validation.types.as_table();
    let mut id = ty.semantic_id();
    while let Type::Alias(_, target) = types.get(id) {
        id = *target;
    }
    match types.get(id) {
        Type::Struct(def_id) => Some(*def_id),
        _ => None,
    }
}

/// Resolve the semantic `MirType` of a tensor parameter or class tensor field.
#[must_use]
pub fn resource_tensor_type(
    source_local: Option<MirLocalId>,
    source_field: Option<Symbol>,
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Option<MirType> {
    let local = source_local?;
    let param = function.params.iter().find(|param| param.local == local)?;
    match source_field {
        None => Some(param.ty),
        Some(field) => {
            let def_id = struct_def_of_type(param.ty, validation)?;
            validation.struct_fields.get(&def_id)?.get(&field).copied()
        }
    }
}

/// Collect live field usage per `Type::Struct` parameter across `function`.
///
/// Tracks copy aliases through MIR `Temp` bindings so both direct `p.field[[i]]` accesses
/// and materialized aliases (including `TensorExtent` and `TensorShift`/`TensorLimes` chains) keep
/// their backing field live and attribute writes accurately.
#[must_use]
pub fn collect_class_param_uses(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> FxHashMap<MirLocalId, ClassParamUse> {
    let mut raw: FxHashMap<MirLocalId, RawUse> = FxHashMap::default();
    for param in &function.params {
        if let Some(struct_def) = struct_def_of_type(param.ty, validation) {
            raw.insert(
                param.local,
                RawUse {
                    struct_def,
                    param_mode: param.mode,
                    used: FxHashSet::default(),
                    written: FxHashSet::default(),
                    whole_used: false,
                },
            );
        }
    }
    if raw.is_empty() {
        return FxHashMap::default();
    }

    let aliases = collect_aliases(function, &raw);
    let mut collector = UsageCollector {
        aliases: &aliases,
        uses: &mut raw,
    };
    collector.visit_function(function);

    raw.into_iter()
        .map(|(param_local, info)| (param_local, info.finish(param_local, validation)))
        .collect()
}

struct RawUse {
    struct_def: DefId,
    param_mode: MirParamMode,
    used: FxHashSet<Symbol>,
    written: FxHashSet<Symbol>,
    whole_used: bool,
}

impl RawUse {
    fn finish(
        self,
        param_local: MirLocalId,
        validation: &MirValidationContext<'_>,
    ) -> ClassParamUse {
        let mut uniform_fields = Vec::new();
        let mut tensor_fields = Vec::new();
        let mut used_fields = self.used;
        let written_fields = self.written;

        if let (Some(order), Some(fields)) = (
            validation.struct_field_order.get(&self.struct_def),
            validation.struct_fields.get(&self.struct_def),
        ) {
            let mutable_set = validation.mutable_struct_fields.get(&self.struct_def);
            for &name in order {
                if !self.whole_used && !used_fields.contains(&name) {
                    continue;
                }
                if self.whole_used {
                    used_fields.insert(name);
                }
                let Some(&field_ty) = fields.get(&name) else {
                    continue;
                };
                if is_tensor_field_type(field_ty, validation) {
                    let declared_mutable = mutable_set.is_some_and(|set| set.contains(&name));
                    let writable = self.param_mode == MirParamMode::MutRef && declared_mutable;
                    let written_in_body = written_fields.contains(&name);
                    tensor_fields.push(ClassTensorFieldUse {
                        field: name,
                        ty: field_ty,
                        declared_mutable,
                        writable,
                        written_in_body,
                    });
                } else {
                    uniform_fields.push(name);
                }
            }
        }

        ClassParamUse {
            param_local,
            struct_def: self.struct_def,
            param_mode: self.param_mode,
            used_fields,
            written_fields,
            whole_used: self.whole_used,
            uniform_fields,
            tensor_fields,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum AliasKey {
    Local(MirLocalId),
    Temp(MirTempId),
}

impl AliasKey {
    const fn of(base: &MirPlaceBase) -> Self {
        match base {
            MirPlaceBase::Local(local) => Self::Local(*local),
            MirPlaceBase::Temp(temp) => Self::Temp(*temp),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ClassOrigin {
    Whole(MirLocalId),
    Field(MirLocalId, Symbol),
}

fn collect_aliases(
    function: &MirFunction,
    params: &FxHashMap<MirLocalId, RawUse>,
) -> FxHashMap<AliasKey, ClassOrigin> {
    let mut map: FxHashMap<AliasKey, ClassOrigin> = params
        .keys()
        .map(|&local| (AliasKey::Local(local), ClassOrigin::Whole(local)))
        .collect();
    for _ in 0..8 {
        let mut changed = false;
        for block in &function.blocks {
            for stmt in &block.statements {
                if let MirStatementKind::Assign { place, value } = &stmt.kind
                    && place.projections.is_empty()
                    && let MirPlaceBase::Temp(dst_temp) = place.base
                {
                    let resolved = match &value.kind {
                        MirValueKind::Operand(MirOperand::Place(src)) => {
                            match (
                                map.get(&AliasKey::of(&src.base)).copied(),
                                src.projections.as_slice(),
                            ) {
                                (Some(origin), []) => Some(origin),
                                (Some(ClassOrigin::Whole(root)), [MirProjection::Field(field)]) => {
                                    Some(ClassOrigin::Field(root, *field))
                                }
                                _ => None,
                            }
                        }
                        MirValueKind::Operand(MirOperand::Temp(temp)) => {
                            map.get(&AliasKey::Temp(*temp)).copied()
                        }
                        _ => None,
                    };
                    let key = AliasKey::Temp(dst_temp);
                    if let Some(origin) = resolved
                        && map.get(&key).copied() != Some(origin)
                    {
                        map.insert(key, origin);
                        changed = true;
                    }
                } else if let MirStatementKind::RuntimeCall {
                    call,
                    destination: Some(dst),
                } = &stmt.kind
                    && dst.projections.is_empty()
                    && let MirPlaceBase::Temp(dst_temp) = dst.base
                    && matches!(
                        call.intrinsic,
                        MirIntrinsic::TensorLimes(_)
                            | MirIntrinsic::Collection(MirCollectionOp::TensorShift)
                    )
                    && let Some(arg) = call.args.first()
                {
                    let resolved = match arg {
                        MirOperand::Place(src) => {
                            match (
                                map.get(&AliasKey::of(&src.base)).copied(),
                                src.projections.as_slice(),
                            ) {
                                (Some(ClassOrigin::Field(root, field)), []) => {
                                    Some(ClassOrigin::Field(root, field))
                                }
                                (Some(ClassOrigin::Whole(root)), [MirProjection::Field(field)]) => {
                                    Some(ClassOrigin::Field(root, *field))
                                }
                                _ => None,
                            }
                        }
                        MirOperand::Temp(temp) => map.get(&AliasKey::Temp(*temp)).copied(),
                        _ => None,
                    };
                    let key = AliasKey::Temp(dst_temp);
                    if let Some(origin @ ClassOrigin::Field(..)) = resolved
                        && map.get(&key).copied() != Some(origin)
                    {
                        map.insert(key, origin);
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    map
}

struct UsageCollector<'a> {
    aliases: &'a FxHashMap<AliasKey, ClassOrigin>,
    uses: &'a mut FxHashMap<MirLocalId, RawUse>,
}

impl UsageCollector<'_> {
    fn note_place(&mut self, place: &MirPlace, written: bool) {
        match self.aliases.get(&AliasKey::of(&place.base)).copied() {
            Some(ClassOrigin::Field(root, field)) => {
                if let Some(entry) = self.uses.get_mut(&root) {
                    entry.used.insert(field);
                    if written {
                        entry.written.insert(field);
                    }
                }
            }
            Some(ClassOrigin::Whole(root)) => {
                if let Some(MirProjection::Field(field)) = place.projections.first() {
                    if let Some(entry) = self.uses.get_mut(&root) {
                        entry.used.insert(*field);
                        if written {
                            entry.written.insert(*field);
                        }
                    }
                } else if let Some(entry) = self.uses.get_mut(&root) {
                    entry.whole_used = true;
                }
            }
            None => {}
        }
    }
}

impl MirVisitor for UsageCollector<'_> {
    fn visit_stmt(&mut self, stmt: &MirStatement) {
        match &stmt.kind {
            MirStatementKind::Assign { place, value } => {
                let is_temp_alias_rhs = place.projections.is_empty()
                    && matches!(place.base, MirPlaceBase::Temp(_))
                    && matches!(
                        &value.kind,
                        MirValueKind::Operand(MirOperand::Place(src))
                            if self.aliases.contains_key(&AliasKey::of(&src.base))
                                && src.projections.is_empty()
                    );
                if is_temp_alias_rhs {
                    return;
                }
                self.note_place(place, true);
                for projection in &place.projections {
                    if let MirProjection::Index(op) | MirProjection::ProvenIndex(op) = projection {
                        self.visit_operand(op);
                    }
                }
                self.visit_value(value);
            }
            MirStatementKind::Call {
                callee,
                destination,
                args,
            } => {
                self.visit_callee(callee);
                if let Some(dst) = destination {
                    self.note_place(dst, true);
                    for projection in &dst.projections {
                        if let MirProjection::Index(op) | MirProjection::ProvenIndex(op) =
                            projection
                        {
                            self.visit_operand(op);
                        }
                    }
                }
                for arg in args {
                    self.visit_operand(arg);
                }
            }
            MirStatementKind::RuntimeCall { call, destination } => {
                let is_temp_alias_dst = destination.as_ref().is_some_and(|dst| {
                    dst.projections.is_empty()
                        && matches!(dst.base, MirPlaceBase::Temp(_))
                        && matches!(
                            call.intrinsic,
                            MirIntrinsic::TensorLimes(_)
                                | MirIntrinsic::Collection(MirCollectionOp::TensorShift)
                        )
                });
                if !is_temp_alias_dst && let Some(dst) = destination {
                    self.note_place(dst, true);
                    for projection in &dst.projections {
                        if let MirProjection::Index(op) | MirProjection::ProvenIndex(op) =
                            projection
                        {
                            self.visit_operand(op);
                        }
                    }
                }
                self.visit_runtime_call(call);
            }
            MirStatementKind::Construct {
                destination,
                aggregate,
            } => {
                self.note_place(destination, true);
                for projection in &destination.projections {
                    if let MirProjection::Index(op) | MirProjection::ProvenIndex(op) = projection {
                        self.visit_operand(op);
                    }
                }
                self.visit_aggregate(aggregate);
            }
        }
    }

    fn visit_operand(&mut self, operand: &MirOperand) {
        if let MirOperand::Temp(temp) = operand
            && let Some(&origin) = self.aliases.get(&AliasKey::Temp(*temp))
        {
            match origin {
                ClassOrigin::Whole(root) => {
                    if let Some(entry) = self.uses.get_mut(&root) {
                        entry.whole_used = true;
                    }
                }
                ClassOrigin::Field(root, field) => {
                    if let Some(entry) = self.uses.get_mut(&root) {
                        entry.used.insert(field);
                    }
                }
            }
        }
        crate::visit::walk_operand(self, operand);
    }

    fn visit_place(&mut self, place: &MirPlace) {
        self.note_place(place, false);
        crate::visit::walk_place(self, place);
    }
}

#[cfg(test)]
#[path = "class_param_test.rs"]
mod class_param_test;
