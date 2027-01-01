//! Tests of reflected wire shapes and hash sensitivity, including the current
//! artifact-root nested-enum coverage limitation.

use super::{shape_hash_of, trace_registry, wire_shape_hash};
use crate::artifact::HirArtifact;
use serde::{Deserialize, Serialize};
use serde_reflection::{ContainerFormat, Format, VariantFormat};

#[test]
fn mapping_space_variant_is_directly_reflected() {
    let registry = trace_registry::<radix_hir::HirSpaceExprKind>().expect("trace space expression");
    let Some(ContainerFormat::Enum(variants)) = registry.get("HirSpaceExprKind") else {
        panic!("HirSpaceExprKind must be an enum");
    };
    let names: Vec<&str> = variants
        .values()
        .map(|variant| variant.name.as_str())
        .collect();
    assert_eq!(
        names,
        [
            "Named",
            "Paren",
            "Specialize",
            "Refine",
            "Binary",
            "Mapping",
            "Relation",
            "Apply",
            "Binder"
        ]
    );
    let mapping = variants
        .get(&5)
        .expect("Mapping is appended at wire index 5");
    let VariantFormat::Struct(fields) = &mapping.value else {
        panic!("Mapping must have named fields");
    };
    assert_eq!(fields.len(), 2);
    assert_eq!(fields[0].name, "domain");
    assert_eq!(fields[0].value, Format::TypeName("HirSpaceExpr".into()));
    assert_eq!(fields[1].name, "codomain");
    assert_eq!(fields[1].value, Format::TypeName("HirSpaceExpr".into()));
    let apply = variants.get(&7).expect("Apply is appended at wire index 7");
    let VariantFormat::Struct(fields) = &apply.value else {
        panic!("Apply must have named fields");
    };
    assert_eq!(
        fields
            .iter()
            .map(|field| field.name.as_str())
            .collect::<Vec<_>>(),
        ["base", "args"]
    );

    let relation = variants
        .get(&6)
        .expect("Relation is appended at wire index 6");
    let VariantFormat::Struct(fields) = &relation.value else {
        panic!("Relation must have named fields");
    };
    assert_eq!(fields.len(), 2);
    assert_eq!(fields[0].name, "left");
    assert_eq!(fields[0].value, Format::TypeName("HirSpaceExpr".into()));
    assert_eq!(fields[1].name, "right");
    assert_eq!(fields[1].value, Format::TypeName("HirSpaceExpr".into()));

    let binder = variants
        .get(&8)
        .expect("Binder is appended at wire index 8");
    let VariantFormat::Struct(fields) = &binder.value else {
        panic!("Binder must have named fields");
    };
    assert_eq!(
        fields
            .iter()
            .map(|field| field.name.as_str())
            .collect::<Vec<_>>(),
        [
            "op",
            "binder_def_id",
            "binder",
            "binder_span",
            "domain",
            "body"
        ]
    );

    // The current artifact-root tracer does not reach this enum: it leaves
    // HirItemKind with only the provisional Function variant. Consequently
    // the schema-174 artifact hash pin is unchanged; this direct trace proves
    // Mapping's shape, but does not claim the artifact hash covers it. If the
    // nested-enum tracer is fixed, its entry must agree with the direct trace.
    let artifact = trace_registry::<HirArtifact>().expect("trace artifact");
    if let Some(artifact_entry) = artifact.get("HirSpaceExprKind") {
        let ContainerFormat::Enum(artifact_variants) = artifact_entry else {
            panic!("artifact HirSpaceExprKind must be an enum");
        };
        assert_eq!(artifact_variants.get(&5), Some(mapping));
        assert_eq!(artifact_variants.get(&6), Some(relation));
        assert_eq!(artifact_variants.get(&7), Some(apply));
        assert_eq!(artifact_variants.get(&8), Some(binder));
    }
}

#[test]
fn space_ref_apply_is_appended_to_wire_shape() {
    let registry = trace_registry::<radix_types::SpaceRef>().expect("trace space reference");
    let Some(ContainerFormat::Enum(variants)) = registry.get("SpaceRef") else {
        panic!("SpaceRef must be an enum");
    };
    let apply = variants.get(&6).expect("Apply is appended at wire index 6");
    assert_eq!(apply.name, "Apply");
    let VariantFormat::Struct(fields) = &apply.value else {
        panic!("Apply must have named fields");
    };
    assert_eq!(
        fields
            .iter()
            .map(|field| field.name.as_str())
            .collect::<Vec<_>>(),
        ["base", "span"]
    );
}

#[test]
fn relation_space_ref_is_appended_and_ordered() {
    let registry = trace_registry::<radix_types::SpaceRef>().expect("trace space ref");
    let Some(ContainerFormat::Enum(variants)) = registry.get("SpaceRef") else {
        panic!("SpaceRef must be an enum");
    };
    let relation = variants.get(&5).expect("Relation is appended at index 5");
    assert_eq!(relation.name, "Relation");
    let VariantFormat::Struct(fields) = &relation.value else {
        panic!("Relation must have named fields");
    };
    assert_eq!(
        fields
            .iter()
            .map(|field| field.name.as_str())
            .collect::<Vec<_>>(),
        ["left", "right"]
    );
    assert!(
        fields
            .iter()
            .all(|field| field.value == Format::TypeName("SpaceRef".into()))
    );
}

#[derive(Serialize, Deserialize)]
struct Leaf {
    id: u32,
}

#[derive(Serialize, Deserialize)]
struct Base {
    version: u32,
    leaf: Leaf,
}

/// `Base` plus one appended field: the exact shape of an additive change
/// that would shift every later `postcard` byte.
#[derive(Serialize, Deserialize)]
#[serde(rename = "Base")]
struct BaseWithAddedField {
    version: u32,
    leaf: Leaf,
    added: Vec<u32>,
}

/// `Base` whose nested struct gained a field.
#[derive(Serialize, Deserialize)]
#[serde(rename = "Base")]
struct BaseWithNestedField {
    version: u32,
    leaf: LeafWithField,
}

#[derive(Serialize, Deserialize)]
#[serde(rename = "Leaf")]
struct LeafWithField {
    id: u32,
    extra: bool,
}

/// `Base` with its two fields swapped.
#[derive(Serialize, Deserialize)]
#[serde(rename = "Base")]
struct BaseReordered {
    leaf: Leaf,
    version: u32,
}

#[derive(Serialize, Deserialize)]
enum Choice {
    One,
    Two(u32),
}

#[derive(Serialize, Deserialize)]
#[serde(rename = "Choice")]
enum ChoiceWithVariant {
    One,
    Two(u32),
    Three { flag: bool },
}

#[derive(Serialize, Deserialize)]
struct HoldsChoice {
    choice: Choice,
}

#[derive(Serialize, Deserialize)]
#[serde(rename = "HoldsChoice")]
struct HoldsChoiceWithVariant {
    choice: ChoiceWithVariant,
}

#[test]
fn artifact_shape_is_traceable() {
    let derived = shape_hash_of::<HirArtifact>().expect("the artifact shape must trace");
    assert_ne!(derived, 0, "0 is the untraceable-shape fallback");
    assert_eq!(wire_shape_hash(), derived);
}

#[test]
fn shape_hash_is_deterministic() {
    let first = shape_hash_of::<Base>().expect("trace");
    let second = shape_hash_of::<Base>().expect("trace");
    assert_eq!(first, second);
    assert_eq!(wire_shape_hash(), wire_shape_hash());
    assert_eq!(
        wire_shape_hash(),
        shape_hash_of::<HirArtifact>().expect("trace")
    );
}

#[test]
fn adding_a_field_to_a_serialized_struct_changes_the_hash() {
    let before = shape_hash_of::<Base>().expect("trace");
    let after = shape_hash_of::<BaseWithAddedField>().expect("trace");
    assert_ne!(
        before, after,
        "an appended field must change the shape hash"
    );
}

#[test]
fn adding_a_field_to_a_nested_struct_changes_the_hash() {
    let before = shape_hash_of::<Base>().expect("trace");
    let after = shape_hash_of::<BaseWithNestedField>().expect("trace");
    assert_ne!(
        before, after,
        "a field added to a reachable struct must change the shape hash"
    );
}

#[test]
fn reordering_fields_changes_the_hash() {
    let before = shape_hash_of::<Base>().expect("trace");
    let after = shape_hash_of::<BaseReordered>().expect("trace");
    assert_ne!(
        before, after,
        "positional wire: field order is part of the shape"
    );
}

#[test]
fn adding_an_enum_variant_changes_the_hash() {
    let before = shape_hash_of::<HoldsChoice>().expect("trace");
    let after = shape_hash_of::<HoldsChoiceWithVariant>().expect("trace");
    assert_ne!(
        before, after,
        "a variant added to a reachable enum must change the shape hash"
    );
}

/// The real artifact's description reaches the presentation sidecar fields
/// that were added without a version bump, so the same mechanism would have
/// caught them.
#[test]
fn artifact_shape_covers_nested_presentation_fields() {
    let registry = trace_registry::<HirArtifact>().expect("trace artifact shape");
    let Some(ContainerFormat::Struct(fields)) = registry.get("HirPresentation") else {
        panic!("HirPresentation must be reachable from HirArtifact");
    };
    let names: Vec<&str> = fields.iter().map(|field| field.name.as_str()).collect();
    for expected in [
        "trivia",
        "exprs",
        "loops",
        "bindings",
        "decls",
        "test_hooks",
    ] {
        assert!(names.contains(&expected), "missing {expected} in {names:?}");
    }
    let Some(ContainerFormat::Struct(expr_fields)) = registry.get("HirExprPresentation") else {
        panic!("HirExprPresentation must be reachable from HirArtifact");
    };
    let expr_names: Vec<&str> = expr_fields.iter().map(|f| f.name.as_str()).collect();
    for expected in ["marks", "payloads"] {
        assert!(
            expr_names.contains(&expected),
            "missing {expected} in {expr_names:?}"
        );
    }
    for enum_name in [
        "HirExprMark",
        "HirExprPayload",
        "HirDefMark",
        "HirEntryPresentation",
        "HirDiscardAwait",
    ] {
        assert!(
            matches!(registry.get(enum_name), Some(ContainerFormat::Enum(_))),
            "{enum_name} enum must be traced in wire shape"
        );
    }
    let Some(ContainerFormat::Struct(root)) = registry.get("HirArtifact") else {
        panic!("HirArtifact must be the traced root");
    };
    assert!(
        root.iter()
            .any(|field| field.name == "shape_hash" && matches!(field.value, Format::U64)),
        "the artifact header must carry the shape hash as a u64"
    );
}

#[test]
fn shared_syntax_wire_enums_use_english_variants() {
    for (name, registry, expected) in [
        (
            "GenericParamKind",
            trace_registry::<radix_syntax::GenericParamKind>().unwrap(),
            &["Type", "Size", "Policy"][..],
        ),
        (
            "FieldModifier",
            trace_registry::<radix_syntax::FieldModifier>().unwrap(),
            &["Let", "Mut", "Const"][..],
        ),
        (
            "Visibility",
            trace_registry::<radix_syntax::Visibility>().unwrap(),
            &["Private", "Public"][..],
        ),
    ] {
        let Some(ContainerFormat::Enum(variants)) = registry.get(name) else {
            panic!("{name} must be an enum");
        };
        let actual: Vec<&str> = variants
            .values()
            .map(|variant| variant.name.as_str())
            .collect();
        assert_eq!(actual, expected, "wire variants for {name}");
    }
    assert!(crate::SCHEMA_VERSION >= 106);
}
