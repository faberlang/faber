//! Recursive type indirection for the Rust carrier (D12.2).
//!
//! Faber values have reference semantics, so a `genus` or `discretio` may
//! name itself in its own fields (`discretio Expr { Adde { Expr sinister } }`,
//! `genus Nodus { Nodus ∪ nihil sequens }`). Rust stores fields inline, so a
//! type that contains itself has no finite size (rustc E0072). This module
//! finds the strongly connected components of the declared type graph and
//! marks every field whose inline storage reaches a type in its owner's
//! component. Those fields render as `Box<T>` (or `Option<Box<T>>` when
//! nullable); construction boxes, reads unbox, match bindings unbox at arm
//! entry. Heap collections (`lista`, `tabula`, …) and trait objects already
//! break a cycle and add no edge.
//!
//! `Box` is the right pointer: the Rust carrier stores genus values as owned
//! structs and expresses aliasing as borrows (mutability-engine D-1), so the
//! boxed child is uniquely owned exactly like an inline one.

use handroll::{FxHashMap, FxHashSet};
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_types::{AppliedArg, Type, TypeId, TypeTable};

/// Storage shape of one boxed field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoxedField {
    /// `T` stored as `Box<T>`.
    Direct,
    /// `T ∪ nihil` (or a voluntary field) stored as `Option<Box<T>>`.
    Nullable,
}

/// One declared field as the cycle analysis sees it.
pub struct FieldEdge {
    /// The field's storage owner: the struct `DefId`, or the variant `DefId`
    /// for a discretio payload field.
    pub owner: DefId,
    /// The graph node the owner belongs to: the struct itself, or the enum
    /// that declares the variant.
    pub node: DefId,
    pub name: Symbol,
    pub ty: TypeId,
    /// Voluntary (`optional`) field whose non-option type stores `Option<T>`.
    pub sponte: bool,
}

/// Fields that close a cycle in the declared type graph, keyed by
/// `(storage owner, field name)`.
#[must_use]
pub fn boxed_fields(
    fields: &[FieldEdge],
    types: &TypeTable,
) -> FxHashMap<(DefId, Symbol), BoxedField> {
    let nodes: FxHashSet<DefId> = fields.iter().map(|field| field.node).collect();
    let mut edges: FxHashMap<DefId, Vec<DefId>> = FxHashMap::default();
    let mut reach: Vec<Vec<DefId>> = Vec::with_capacity(fields.len());
    for field in fields {
        let mut targets = Vec::new();
        inline_nominals(field.ty, types, &mut targets, 0);
        targets.retain(|target| nodes.contains(target));
        edges
            .entry(field.node)
            .or_default()
            .extend(targets.iter().copied());
        reach.push(targets);
    }

    let component = radix_types::type_graph::strongly_connected_components(&nodes, &edges);
    let mut boxed = FxHashMap::default();
    for (field, targets) in fields.iter().zip(&reach) {
        let owner_component = component.get(&field.node);
        if targets
            .iter()
            .any(|target| component.get(target) == owner_component)
        {
            let nullable = field.sponte || matches!(types.get(field.ty), Type::Option(_));
            boxed.insert(
                (field.owner, field.name),
                if nullable {
                    BoxedField::Nullable
                } else {
                    BoxedField::Direct
                },
            );
        }
    }
    boxed
}

/// Nominal types stored inline (no heap indirection) by a Rust field of
/// this type.
fn inline_nominals(ty: TypeId, types: &TypeTable, out: &mut Vec<DefId>, depth: usize) {
    // Type ids are acyclic in practice; the bound only guards malformed tables.
    if depth > 64 {
        return;
    }
    let next = depth + 1;
    match types.get(ty) {
        Type::Struct(def) | Type::Enum(def) => out.push(*def),
        Type::Option(inner) | Type::Alias(_, inner) => inline_nominals(*inner, types, out, next),
        Type::Tuple(members) | Type::Union(members) => {
            for member in members {
                inline_nominals(*member, types, out, next);
            }
        }
        Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. }
        | Type::BoundedQueue { element, .. }
        | Type::BoundedStack { element, .. } => inline_nominals(*element, types, out, next),
        Type::Applied(base, args) => {
            inline_nominals(*base, types, out, next);
            for arg in args {
                if let AppliedArg::Type(arg) = arg {
                    inline_nominals(*arg, types, out, next);
                }
            }
        }
        _ => {}
    }
}

/// Rust storage type of a boxed field.
#[must_use]
pub fn boxed_field_rust_type(
    codegen: &crate::module::RustCodegen<'_>,
    boxed: BoxedField,
    ty: TypeId,
    types: &TypeTable,
) -> String {
    let box_ty = codegen.rust_box_path();
    match (boxed, types.get(ty)) {
        (BoxedField::Nullable, Type::Option(inner)) => format!(
            "Option<{box_ty}<{}>>",
            crate::types::owned_type_to_rust(codegen, *inner, types)
        ),
        (BoxedField::Nullable, _) => format!(
            "Option<{box_ty}<{}>>",
            crate::types::owned_type_to_rust(codegen, ty, types)
        ),
        (BoxedField::Direct, _) => format!(
            "{box_ty}<{}>",
            crate::types::owned_type_to_rust(codegen, ty, types)
        ),
    }
}
