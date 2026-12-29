//! Move validation schemas into the same definition namespace as linked MIR.

use super::{DefId, HashMap, field_order_is_subsequence};
use handroll::FxHashMap;

/// Move all owners together. A destination may still be occupied by an
/// unrelated source, and several source views can share a destination.
fn move_field_rows<T>(rows: &mut FxHashMap<DefId, T>, owner: impl Fn(DefId) -> DefId)
where
    T: Default + IntoIterator + Extend<<T as IntoIterator>::Item>,
{
    for (def, fields) in std::mem::take(rows) {
        rows.entry(owner(def)).or_default().extend(fields);
    }
}

/// Re-key struct and variant metadata before applying the linked supplement.
pub(super) fn rewrite_validation_def_ids(
    context: &mut radix_mir::MirValidationContext<'_>,
    variant_remap: &HashMap<DefId, DefId>,
    struct_remap: &HashMap<DefId, DefId>,
) {
    let remap_variant = |id: DefId| variant_remap.get(&id).copied().unwrap_or(id);
    let remap_nominal = |id: DefId| struct_remap.get(&id).copied().unwrap_or(id);

    // A fieldless struct's order is compatible with every field list. Leaving
    // a stale owner here would let apply() keep a foreign, longer schema.
    if !struct_remap.is_empty() {
        move_field_rows(&mut context.struct_fields, remap_nominal);
        move_field_rows(&mut context.optional_struct_fields, remap_nominal);
        move_field_rows(&mut context.nullable_struct_fields, remap_nominal);
        move_field_rows(&mut context.mutable_struct_fields, remap_nominal);
        move_field_rows(&mut context.json_struct_field_keys, remap_nominal);
        for (def, order) in std::mem::take(&mut context.struct_field_order) {
            let current = context
                .struct_field_order
                .entry(remap_nominal(def))
                .or_default();
            if field_order_is_subsequence(current, &order) {
                *current = order;
            }
        }
    }

    // Parameter rows still carry source-local keys at this transition. A source
    // key can equal another nominal's destination, so leaving them in place
    // lets apply() retain the wrong arity at that destination.
    context.struct_type_params = std::mem::take(&mut context.struct_type_params)
        .into_iter()
        .map(|(def, params)| (remap_nominal(def), params))
        .collect();
    context.enum_type_params = std::mem::take(&mut context.enum_type_params)
        .into_iter()
        .map(|(def, params)| (remap_nominal(def), params))
        .collect();

    for (def, fields) in std::mem::take(&mut context.variant_fields) {
        let slot = context
            .variant_fields
            .entry(remap_variant(def))
            .or_default();
        for (name, ty) in fields {
            slot.entry(name).or_insert(ty);
        }
    }

    for (def, order) in std::mem::take(&mut context.variant_field_order) {
        context
            .variant_field_order
            .entry(remap_variant(def))
            .or_insert(order);
    }

    for (def, name) in std::mem::take(&mut context.display_names) {
        let dest = variant_remap
            .get(&def)
            .or_else(|| struct_remap.get(&def))
            .copied()
            .unwrap_or(def);
        context.display_names.entry(dest).or_insert(name);
    }

    for (variant, parent) in std::mem::take(&mut context.variant_parents) {
        context
            .variant_parents
            .entry(remap_variant(variant))
            .or_insert(remap_nominal(parent));
    }

    context.conversion_faults = context
        .conversion_faults
        .iter()
        .copied()
        .map(remap_nominal)
        .collect();
    for (enum_def, variants) in std::mem::take(&mut context.enum_variants) {
        context
            .enum_variants
            .entry(remap_nominal(enum_def))
            .or_insert_with(|| variants.into_iter().map(remap_variant).collect());
    }
    // The conversation-owner identities are validation metadata too. They must
    // follow their struct types into the package's canonical nominal namespace,
    // or linked MIR has canonical receiver DefIds but source-local expected IDs.
    context.sermo_def = context.sermo_def.map(remap_nominal);
    context.meus_def = context.meus_def.map(remap_nominal);
    context.tuus_def = context.tuus_def.map(remap_nominal);
    context.rebuild_variant_positions();
}
