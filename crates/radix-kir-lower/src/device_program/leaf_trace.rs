//! Resolve aggregate leaves without treating an aggregate as a storage resource.

use std::collections::BTreeMap;

use radix_lexer::Symbol;
use radix_mir::{
    MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlockId, MirConstant, MirFunction,
    MirOperand, MirPlaceBase, MirProjection, MirStatementKind, MirValueKind,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeafMember {
    Field(Symbol),
    Slot(u32),
}

/// Statement boundary in one MIR function (the index is exclusive when reading).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct LeafSite(pub MirBlockId, pub usize);

/// The exact reaching definition of a leaf, or a live-in at the region boundary.
#[derive(Debug, Clone, PartialEq)]
pub struct LeafValue {
    pub base: MirPlaceBase,
    pub path: Vec<LeafMember>,
    pub definition: Option<LeafSite>,
}

pub fn projection_path(projections: &[MirProjection]) -> Option<Vec<LeafMember>> {
    projections
        .iter()
        .map(|projection| match projection {
            MirProjection::Field(label) => Some(LeafMember::Field(*label)),
            MirProjection::Index(MirOperand::Constant(MirConstant::Int(index)))
            | MirProjection::ProvenIndex(MirOperand::Constant(MirConstant::Int(index))) => {
                Some(LeafMember::Slot(u32::try_from(*index).ok()?))
            }
            _ => None,
        })
        .collect()
}

pub fn aggregate_member(kind: &MirStatementKind, member: LeafMember) -> Option<&MirOperand> {
    let MirStatementKind::Construct { aggregate, .. } = kind else {
        return None;
    };
    match (&aggregate.kind, &aggregate.fields, member) {
        (MirAggregateKind::Record, MirAggregateFields::Named(fields), LeafMember::Field(label)) => {
            let mut matches = fields.iter().filter(|field| field.name == label);
            let first = matches.next()?;
            matches.next().is_none().then_some(&first.value)
        }
        (MirAggregateKind::Tuple, MirAggregateFields::Ordered(items), LeafMember::Slot(slot)) => {
            if items
                .iter()
                .any(|item| matches!(item, MirAggregateItem::Spread(_)))
            {
                return None;
            }
            match items.get(slot as usize)? {
                MirAggregateItem::Operand(value) => Some(value),
                MirAggregateItem::Spread(_) => None,
            }
        }
        _ => None,
    }
}

/// Trace copies and aggregate assembly along a caller-proven acyclic chain of unique
/// predecessors (without terminator writes). A read without a writer is a region live-in.
/// Projected writes are opaque, and constants are not storage identities.
pub fn trace_leaf(
    function: &MirFunction,
    mut site: LeafSite,
    predecessors: &BTreeMap<MirBlockId, MirBlockId>,
    operand: &MirOperand,
    path: &[LeafMember],
) -> Option<LeafValue> {
    let mut block = function.blocks.iter().find(|block| block.id == site.0)?;
    let mut operand = operand;
    let mut path = path.to_vec();
    loop {
        let (base, prefix) = match operand {
            MirOperand::Place(place) => (place.base.clone(), projection_path(&place.projections)?),
            MirOperand::Temp(temp) => (MirPlaceBase::Temp(*temp), Vec::new()),
            MirOperand::Value(id) => {
                let (index, value) = block
                    .statements
                    .get(..site.1)?
                    .iter()
                    .enumerate()
                    .rev()
                    .find_map(|(index, stmt)| match &stmt.kind {
                        MirStatementKind::Assign { place, value }
                            if value.id == *id && place.projections.is_empty() =>
                        {
                            Some((index, (place.base.clone(), &value.kind)))
                        }
                        _ => None,
                    })?;
                site.1 = index;
                if let MirValueKind::Operand(input) = value.1 {
                    operand = input;
                    continue;
                }
                return Some(LeafValue {
                    base: value.0,
                    path,
                    definition: Some(site),
                });
            }
            MirOperand::Constant(_) => return None,
        };
        path.splice(..0, prefix);
        let (index, writer) = loop {
            if let Some(writer) = block
                .statements
                .get(..site.1)?
                .iter()
                .enumerate()
                .rev()
                .find(|(_, stmt)| {
                    radix_mir::read_analysis::statement_destination_place(stmt)
                        .is_some_and(|place| place.base == base)
                })
            {
                break writer;
            }
            let Some(previous) = predecessors.get(&site.0) else {
                return Some(LeafValue {
                    base,
                    path,
                    definition: None,
                });
            };
            block = function.blocks.iter().find(|block| block.id == *previous)?;
            site = LeafSite(*previous, block.statements.len());
        };
        site.1 = index;
        if !radix_mir::read_analysis::statement_destination_place(writer)?
            .projections
            .is_empty()
        {
            return None;
        }
        if let MirStatementKind::Assign { value, .. } = &writer.kind
            && let MirValueKind::Operand(input) = &value.kind
        {
            operand = input;
            continue;
        }
        if let Some(&member) = path.first()
            && matches!(writer.kind, MirStatementKind::Construct { .. })
        {
            operand = aggregate_member(&writer.kind, member)?;
            path.remove(0);
            continue;
        }
        return Some(LeafValue {
            base,
            path,
            definition: Some(site),
        });
    }
}

/// Position and field path in the original result, never a physical binding index.
pub fn result_path(
    function: &MirFunction,
    types: &radix_types::TypeTable,
    slot: u32,
    fields: &[Symbol],
) -> Option<Vec<LeafMember>> {
    let (_, ty) = types.peel_access_marker(function.return_ty.semantic_id());
    let mut path = Vec::new();
    if let radix_types::Type::Tuple(elements) = types.get(ty) {
        elements.get(slot as usize)?;
        path.push(LeafMember::Slot(slot));
    } else if slot != 0 {
        return None;
    }
    path.extend(fields.iter().copied().map(LeafMember::Field));
    Some(path)
}

/// A unique straight-line return boundary for an optimizer or generated companion.
pub fn return_value(function: &MirFunction) -> Option<(LeafSite, &MirOperand)> {
    let [block] = function.blocks.as_slice() else {
        return None;
    };
    let radix_mir::MirTerminatorKind::Return(Some(operand)) = &block.terminator.kind else {
        return None;
    };
    Some((LeafSite(block.id, block.statements.len()), operand))
}

/// Tensor endpoints of an original signature type. All paths come from the structural schema.
pub fn tensor_paths(
    ty: radix_types::TypeId,
    types: &radix_types::TypeTable,
    interner: &radix_lexer::Interner,
) -> Vec<(super::TrainingLeafPath, radix_types::TypeId)> {
    let (_, ty) = types.peel_access_marker(ty);
    match types.get(ty) {
        radix_types::Type::Tensor(..) => vec![(super::TrainingLeafPath::default(), ty)],
        radix_types::Type::Record(_) => {
            radix_types::record_projection::RecordLeafSchema::extract_shape(ty, types, interner)
                .map(|schema| {
                    schema
                        .leaves()
                        .iter()
                        .filter(|leaf| leaf.tensor.is_some())
                        .map(|leaf| (super::TrainingLeafPath(leaf.key.path.clone()), leaf.ty))
                        .collect()
                })
                .unwrap_or_default()
        }
        _ => Vec::new(),
    }
}
