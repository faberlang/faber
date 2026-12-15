//! Behavioral proofs for static record contracts; runtime gradients are outside this unit.

use crate::companion_abi::{
    GradientSlot, differentiates, gradient_slot, gradient_slot_with_selection,
};
use crate::record_projection::{
    FieldPath, ProjectionError, RECORD_GRADIENT_SPARSE_UNSETTLED, RecordLeafSchema,
};
use crate::{
    AppliedArg, DefId, IndexExpr, NumericWidth, Primitive, SemanticMutability, Type, TypeId,
    TypeTable,
};
use radix_lexer::{Interner, Symbol};

#[test]
fn record_projection_refuses_unresolved_shape_holes() {
    let mut types = TypeTable::new();
    let mut names = Interner::new();
    let field = names.intern("weight");
    let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let unspecified = types.intern_index(IndexExpr::Unspecified);
    let inference = types.intern_index(IndexExpr::Infer(crate::IndexVar(1)));
    let inference_axis = types.intern_index(IndexExpr::Tuple(vec![inference]));
    for shape in [unspecified, inference, inference_axis] {
        let tensor = types.tensor_with_shape(element, shape);
        let record = types.record([(field, tensor)]);
        assert!(matches!(
            RecordLeafSchema::extract(DefId(1), record, &types, &names),
            Err(ProjectionError::UnresolvedShape { .. })
        ));
    }
}

struct Fixture {
    types: TypeTable,
    names: Interner,
    model: TypeId,
    encoder: Symbol,
    weight: Symbol,
    frozen: Symbol,
    step: Symbol,
    enabled: Symbol,
    integer_tensor: Symbol,
    f32_ty: TypeId,
    f64_ty: TypeId,
}

impl Fixture {
    fn new() -> Self {
        let mut names = Interner::new();
        // Deliberately unlike lexical ordering.
        let weight = names.intern("weight");
        let step = names.intern("step");
        let frozen = names.intern("frozen");
        let encoder = names.intern("encoder");
        let bias = names.intern("bias");
        let enabled = names.intern("enabled");
        let integer_tensor = names.intern("integer_tensor");
        let n = names.intern("N");
        let mut types = TypeTable::new();
        let f16_ty = types.sized_numeric(Primitive::Float, NumericWidth::F16);
        let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
        let f64_ty = types.sized_numeric(Primitive::Float, NumericWidth::F64);
        let n = types.intern_index(IndexExpr::Param(n));
        let two = types.intern_index(IndexExpr::Literal(2));
        let weight_shape = types.intern_index(IndexExpr::Tuple(vec![n, two]));
        let bias_shape = types.intern_index(IndexExpr::Tuple(vec![two]));
        let w = types.tensor_with_shape(f32_ty, weight_shape);
        let b = types.tensor_with_shape(f16_ty, bias_shape);
        let i = types.tensor_with_shape(types.primitive(Primitive::Int), bias_shape);
        let block = types.record([(weight, w), (bias, b)]);
        let alias = types.intern(Type::Alias(DefId(1), block));
        let access = types.intern(Type::Ref(SemanticMutability::Immutable, alias));
        let model = types.record([
            (step, types.primitive(Primitive::Int)),
            (frozen, w),
            (encoder, access),
            (enabled, types.primitive(Primitive::Bool)),
            (integer_tensor, i),
        ]);
        Self {
            types,
            names,
            model,
            encoder,
            weight,
            frozen,
            step,
            enabled,
            integer_tensor,
            f32_ty,
            f64_ty,
        }
    }

    fn schema(&self) -> Result<RecordLeafSchema, ProjectionError> {
        RecordLeafSchema::extract(DefId(100), self.model, &self.types, &self.names)
    }

    fn paths(&self, paths: impl IntoIterator<Item = FieldPath>) -> Vec<String> {
        paths
            .into_iter()
            .map(|path| {
                path.into_iter()
                    .map(|s| self.names.resolve(s))
                    .collect::<Vec<_>>()
                    .join(".")
            })
            .collect()
    }
}

#[test]
fn record_projection_extracts_nested_metadata_in_lexical_order() -> Result<(), ProjectionError> {
    let f = Fixture::new();
    let schema = f.schema()?;
    assert_eq!(
        f.paths(schema.leaves().iter().map(|leaf| leaf.key.path.clone())),
        [
            "enabled",
            "encoder.bias",
            "encoder.weight",
            "frozen",
            "integer_tensor",
            "step"
        ]
    );
    assert_eq!(
        schema
            .leaves()
            .iter()
            .filter(|leaf| leaf.tensor.is_some())
            .count(),
        4
    );
    assert!(
        schema
            .leaves()
            .iter()
            .filter(|leaf| leaf.tensor.is_none())
            .all(|leaf| leaf.key.path == [f.enabled] || leaf.key.path == [f.step])
    );
    Ok(())
}

#[test]
fn record_projection_ignores_metadata_and_omits_frozen_leaves() -> Result<(), ProjectionError> {
    let f = Fixture::new();
    let schema = f.schema()?;
    let selected = schema.select(&[vec![f.encoder]], &f.types)?;
    assert_eq!(
        f.paths(selected.leaves().iter().map(|leaf| leaf.key.path.clone())),
        ["encoder.bias", "encoder.weight"]
    );
    // Selection describes a cotangent slot even if its eventual mathematical value is zero.
    assert_eq!(selected.leaves().len(), 2);
    assert_eq!(
        schema.select(&[vec![f.step]], &f.types),
        Err(ProjectionError::NonDifferentiable { path: vec![f.step] })
    );
    assert_eq!(
        schema.select(&[vec![f.integer_tensor]], &f.types),
        Err(ProjectionError::NonDifferentiable {
            path: vec![f.integer_tensor]
        })
    );
    assert_eq!(schema.select(&[vec![]], &f.types)?.leaves().len(), 3);
    Ok(())
}

#[test]
fn record_projection_refuses_unknown_duplicate_and_overlapping_selectors()
-> Result<(), ProjectionError> {
    let mut f = Fixture::new();
    let unknown = f.names.intern("missing");
    let schema = f.schema()?;
    assert_eq!(
        schema.select(&[vec![unknown]], &f.types),
        Err(ProjectionError::UnknownPath {
            path: vec![unknown]
        })
    );
    for paths in [
        vec![vec![f.encoder], vec![f.encoder]],
        vec![vec![f.encoder], vec![f.encoder, f.weight]],
        vec![vec![f.encoder, f.weight], vec![f.encoder]],
        vec![vec![], vec![f.step]],
    ] {
        assert_eq!(
            schema.select(&paths, &f.types),
            Err(ProjectionError::Overlap {
                first: paths[0].clone(),
                second: paths[1].clone()
            })
        );
    }
    Ok(())
}

#[test]
fn record_projection_preserves_symbolic_shapes_and_maps_mixed_moment_dtypes()
-> Result<(), ProjectionError> {
    let mut f = Fixture::new();
    let selected = f.schema()?.select(&[vec![f.encoder]], &f.types)?;
    let gradient = selected.project(&mut f.types)?;
    let observed = RecordLeafSchema::extract(DefId(200), gradient, &f.types, &f.names)?;
    for (source, output) in selected.leaves().iter().zip(observed.leaves()) {
        assert_eq!(source.tensor, output.tensor);
        assert_eq!(source.key.path, output.key.path);
    }
    let f32_ty = f.f32_ty;
    let f64_ty = f.f64_ty;
    let weight = f.weight;
    let element_for = |leaf: &crate::record_projection::RecordLeaf| {
        if leaf.key.path.last() == Some(&weight) {
            f64_ty
        } else {
            f32_ty
        }
    };
    let moments = selected.map_elements(&mut f.types, element_for)?;
    selected.validate_counterpart(moments, &f.types, &f.names, element_for)?;
    assert!(matches!(
        selected.validate_counterpart(moments, &f.types, &f.names, |_| f32_ty),
        Err(ProjectionError::ElementMismatch { .. })
    ));
    let integer = f.types.primitive(Primitive::Int);
    assert!(matches!(
        selected.map_elements(&mut f.types, |_| integer),
        Err(ProjectionError::InvalidMappedElement { .. })
    ));
    Ok(())
}

#[test]
fn record_projection_identity_uses_root_and_path_never_equal_types() -> Result<(), ProjectionError>
{
    let f = Fixture::new();
    let schema = f.schema()?;
    let w = schema
        .leaves()
        .iter()
        .find(|leaf| leaf.key.path == [f.encoder, f.weight])
        .expect("weight");
    let frozen = schema
        .leaves()
        .iter()
        .find(|leaf| leaf.key.path == [f.frozen])
        .expect("frozen");
    assert_eq!(w.ty, frozen.ty);
    assert_ne!(w.key, frozen.key);
    let other = RecordLeafSchema::extract(DefId(101), f.model, &f.types, &f.names)?;
    assert_ne!(schema.leaves()[0].key, other.leaves()[0].key);
    Ok(())
}

#[test]
fn record_projection_rejects_opaque_carriers_and_nonrecord_roots() {
    let mut f = Fixture::new();
    let scalar = f.types.primitive(Primitive::Int);
    let shape = f.types.intern_index(IndexExpr::Literal(2));
    let tensor = f.types.tensor_with_shape(f.f32_ty, shape);
    for ty in [scalar, tensor] {
        assert_eq!(
            RecordLeafSchema::extract(DefId(1), ty, &f.types, &f.names),
            Err(ProjectionError::ExpectedRecord { path: vec![], ty })
        );
    }
    let applied = f
        .types
        .intern(Type::Applied(f.model, vec![AppliedArg::Type(f.f32_ty)]));
    let hidden = f.types.array(tensor);
    let enumeration = f.types.intern(Type::Enum(DefId(400)));
    for ty in [
        applied,
        hidden,
        enumeration,
        f.types.primitive(Primitive::Unknown),
    ] {
        let model = f.types.record([(f.weight, ty)]);
        assert_eq!(
            RecordLeafSchema::extract(DefId(1), model, &f.types, &f.names),
            Err(ProjectionError::UnsupportedType {
                path: vec![f.weight],
                ty
            })
        );
    }
}

#[test]
fn record_projection_detects_missing_extra_metadata_and_wrong_shapes() -> Result<(), ProjectionError>
{
    let mut f = Fixture::new();
    let selected = f.schema()?.select(&[vec![f.encoder, f.weight]], &f.types)?;
    let empty = f.types.record([]);
    assert!(matches!(
        selected.validate_counterpart(empty, &f.types, &f.names, |_| f.f32_ty),
        Err(ProjectionError::MissingLeaf { .. })
    ));
    let valid = selected.project(&mut f.types)?;
    let Type::Record(fields) = f.types.get(valid) else {
        panic!("projected root must be a record")
    };
    let encoder = fields[&f.encoder];
    let extra = f.types.record([
        (f.encoder, encoder),
        (f.step, f.types.primitive(Primitive::Int)),
    ]);
    assert_eq!(
        selected.validate_counterpart(extra, &f.types, &f.names, |_| f.f32_ty),
        Err(ProjectionError::ExtraLeaf { path: vec![f.step] })
    );
    let extra_empty = f.types.record([(f.encoder, encoder), (f.step, empty)]);
    assert_eq!(
        selected.validate_counterpart(extra_empty, &f.types, &f.names, |_| f.f32_ty),
        Err(ProjectionError::ExtraLeaf { path: vec![f.step] })
    );
    let wrong_shape = f.types.intern_index(IndexExpr::Tuple(vec![]));
    let tensor = f.types.tensor_with_shape(f.f32_ty, wrong_shape);
    let block = f.types.record([(f.weight, tensor)]);
    let model = f.types.record([(f.encoder, block)]);
    assert!(matches!(
        selected.validate_counterpart(model, &f.types, &f.names, |_| f.f32_ty),
        Err(ProjectionError::ShapeMismatch { .. })
    ));
    let scalar = f.types.primitive(Primitive::Int);
    let block = f.types.record([(f.weight, scalar)]);
    let model = f.types.record([(f.encoder, block)]);
    assert!(matches!(
        selected.validate_counterpart(model, &f.types, &f.names, |_| f.f32_ty),
        Err(ProjectionError::ExpectedTensor { .. })
    ));
    Ok(())
}

#[test]
fn record_projection_empty_selection_is_empty_record() -> Result<(), ProjectionError> {
    let mut f = Fixture::new();
    let selected = f.schema()?.select(&[], &f.types)?;
    let empty = selected.project(&mut f.types)?;
    assert!(matches!(f.types.get(empty), Type::Record(fields) if fields.is_empty()));
    selected.validate_counterpart(empty, &f.types, &f.names, |_| f.f32_ty)?;
    Ok(())
}

#[test]
fn record_projection_order_ignores_field_insertion_and_interner_ids() -> Result<(), ProjectionError>
{
    fn paths(reverse: bool) -> Result<Vec<String>, ProjectionError> {
        let mut names = Interner::new();
        for name in if reverse { ["z", "a"] } else { ["a", "z"] } {
            names.intern(name);
        }
        let a = names.intern("a");
        let z = names.intern("z");
        let mut types = TypeTable::new();
        let shape = types.intern_index(IndexExpr::Tuple(vec![]));
        let tensor = types.tensor_with_shape(types.primitive(Primitive::Float), shape);
        let nested = types.record([(z, tensor), (a, tensor)]);
        let fields = if reverse {
            [(z, tensor), (a, nested)]
        } else {
            [(a, nested), (z, tensor)]
        };
        let model = types.record(fields);
        let schema = RecordLeafSchema::extract(DefId(1), model, &types, &names)?;
        Ok(schema
            .leaves()
            .iter()
            .map(|leaf| {
                leaf.key
                    .path
                    .iter()
                    .map(|s| names.resolve(*s))
                    .collect::<Vec<_>>()
                    .join(".")
            })
            .collect())
    }
    assert_eq!(paths(false)?, ["a.a", "a.z", "z"]);
    assert_eq!(paths(false)?, paths(true)?);
    Ok(())
}

#[test]
fn record_projection_correspondence_uses_structural_shape_equality() -> Result<(), ProjectionError>
{
    let mut f = Fixture::new();
    let selected = f.schema()?.select(&[vec![f.encoder, f.weight]], &f.types)?;
    let source = selected.leaves()[0].tensor.expect("tensor leaf");
    let copied_shape = f
        .types
        .intern_index(f.types.get_index(source.shape).clone());
    assert_ne!(source.shape, copied_shape);
    let tensor = f.types.tensor_with_shape(f.f32_ty, copied_shape);
    let block = f.types.record([(f.weight, tensor)]);
    let counterpart = f.types.record([(f.encoder, block)]);
    selected.validate_counterpart(counterpart, &f.types, &f.names, |_| f.f32_ty)?;
    Ok(())
}

#[test]
fn record_projection_metadata_only_subtrees_still_reject_overlaps() -> Result<(), ProjectionError> {
    let mut f = Fixture::new();
    let metadata = f
        .types
        .record([(f.step, f.types.primitive(Primitive::Int))]);
    let model = f.types.record([(f.encoder, metadata)]);
    let schema = RecordLeafSchema::extract(DefId(1), model, &f.types, &f.names)?;
    assert_eq!(
        schema.select(&[vec![f.encoder]], &f.types),
        Err(ProjectionError::NonDifferentiable {
            path: vec![f.encoder]
        })
    );
    assert_eq!(
        schema.select(&[vec![f.encoder], vec![f.encoder, f.step]], &f.types),
        Err(ProjectionError::Overlap {
            first: vec![f.encoder],
            second: vec![f.encoder, f.step]
        })
    );
    Ok(())
}

#[test]
fn record_projection_alias_cycles_are_typed_refusals() {
    let mut f = Fixture::new();
    let next = TypeId(u32::try_from(f.types.type_count()).expect("test arena fits u32"));
    let cycle = f.types.intern(Type::Alias(DefId(300), next));
    assert_eq!(cycle, next);
    assert_eq!(
        RecordLeafSchema::extract(DefId(1), cycle, &f.types, &f.names),
        Err(ProjectionError::CyclicType {
            path: vec![],
            ty: cycle
        })
    );
}

/// Paths, whether the gradient leaf is still a tensor, and whether it forwards the
/// source type, for the `Model` record of
/// `corpus/device/training-static-facts/model.fab`.
fn model_gradient_leaves(f: &mut Fixture, subtree: Option<FieldPath>) -> Vec<(String, bool, bool)> {
    let schema = f.schema().expect("model schema");
    let selection = match subtree {
        Some(path) => schema.select(&[path], &f.types).expect("subtree selection"),
        None => schema.select(&[vec![]], &f.types).expect("all floats"),
    };
    let gradient = schema
        .gradient_type(&selection, &mut f.types)
        .expect("gradient record");
    let observed = RecordLeafSchema::extract(DefId(300), gradient, &f.types, &f.names)
        .expect("gradient leaves");
    assert_eq!(schema.leaves().len(), observed.leaves().len());
    schema
        .leaves()
        .iter()
        .zip(observed.leaves())
        .map(|(source, output)| {
            let path = f.paths([source.key.path.clone()]).pop().expect("one path");
            assert_eq!(source.key.path, output.key.path);
            (
                path,
                output.tensor.is_some(),
                f.types.equals(source.ty, output.ty),
            )
        })
        .collect()
}

#[test]
fn record_gradient_type_keeps_selected_tensors_and_forwards_metadata() {
    let mut f = Fixture::new();
    let schema = f.schema().expect("model schema");
    let selection = schema.select(&[vec![]], &f.types).expect("all floats");
    let gradient = schema
        .gradient_type(&selection, &mut f.types)
        .expect("gradient record");
    let observed = RecordLeafSchema::extract(DefId(300), gradient, &f.types, &f.names)
        .expect("gradient leaves");
    assert_eq!(
        f.paths(observed.leaves().iter().map(|leaf| leaf.key.path.clone())),
        f.paths(schema.leaves().iter().map(|leaf| leaf.key.path.clone()))
    );
    for (source, output) in schema.leaves().iter().zip(observed.leaves()) {
        assert_eq!(source.tensor, output.tensor);
        assert_eq!(source.ty, output.ty);
    }
    let step = observed
        .leaves()
        .iter()
        .find(|leaf| leaf.key.path == [f.step])
        .expect("step leaf");
    assert_eq!(step.tensor, None);
    assert!(matches!(
        f.types.get(step.ty),
        Type::Primitive(Primitive::Int)
    ));
    assert_eq!(
        model_gradient_leaves(&mut f, None),
        [
            ("enabled".to_owned(), false, true),
            ("encoder.bias".to_owned(), true, true),
            ("encoder.weight".to_owned(), true, true),
            ("frozen".to_owned(), true, true),
            ("integer_tensor".to_owned(), true, true),
            ("step".to_owned(), false, true),
        ]
    );
}

#[test]
fn record_gradient_type_makes_unselected_float_leaves_nihil() {
    let mut f = Fixture::new();
    let schema = f.schema().expect("model schema");
    let selection = schema
        .select(&[vec![f.encoder]], &f.types)
        .expect("encoder selection");
    let gradient = schema
        .gradient_type(&selection, &mut f.types)
        .expect("gradient record");
    let observed = RecordLeafSchema::extract(DefId(300), gradient, &f.types, &f.names)
        .expect("gradient leaves");
    let bias = f.names.lookup("bias").expect("bias label");
    let leaf = |path: &[Symbol]| {
        observed
            .leaves()
            .iter()
            .find(|leaf| leaf.key.path == path)
            .expect("gradient leaf")
    };
    assert!(leaf(&[f.encoder, f.weight]).tensor.is_some());
    assert!(leaf(&[f.encoder, bias]).tensor.is_some());
    let frozen = leaf(&[f.frozen]);
    assert_eq!(frozen.tensor, None);
    assert!(matches!(
        f.types.get(frozen.ty),
        Type::Primitive(Primitive::None)
    ));
    let original_frozen = schema
        .leaves()
        .iter()
        .find(|leaf| leaf.key.path == [f.frozen])
        .expect("frozen leaf")
        .ty;
    assert!(!f.types.equals(frozen.ty, original_frozen));
    assert!(matches!(
        f.types.get(leaf(&[f.step]).ty),
        Type::Primitive(Primitive::Int)
    ));
    let encoder = f.encoder;
    assert_eq!(
        model_gradient_leaves(&mut f, Some(vec![encoder])),
        [
            ("enabled".to_owned(), false, true),
            ("encoder.bias".to_owned(), true, true),
            ("encoder.weight".to_owned(), true, true),
            ("frozen".to_owned(), false, false),
            ("integer_tensor".to_owned(), true, true),
            ("step".to_owned(), false, true),
        ]
    );
}

#[test]
fn record_gradient_type_empty_selection_freezes_all_float_leaves() {
    let mut f = Fixture::new();
    let schema = f.schema().expect("model schema");
    let selection = schema.select(&[], &f.types).expect("empty selection");
    let gradient = schema
        .gradient_type(&selection, &mut f.types)
        .expect("gradient record");
    let observed = RecordLeafSchema::extract(DefId(300), gradient, &f.types, &f.names)
        .expect("gradient leaves");
    assert_eq!(schema.leaves().len(), observed.leaves().len());
    for (source, output) in schema.leaves().iter().zip(observed.leaves()) {
        assert_eq!(source.key.path, output.key.path);
        if source
            .is_floating(&f.types)
            .expect("floating classification")
        {
            assert!(matches!(
                f.types.get(output.ty),
                Type::Primitive(Primitive::None)
            ));
            assert!(!f.types.equals(source.ty, output.ty));
        } else {
            assert!(f.types.equals(source.ty, output.ty));
        }
    }
}

#[test]
fn companion_gradient_slot_keeps_differentiates_tensor_only() {
    let mut f = Fixture::new();
    let shape = f.types.intern_index(IndexExpr::Literal(2));
    let tensor = f.types.tensor_with_shape(f.f32_ty, shape);
    assert!(differentiates(tensor, &f.types));
    assert_eq!(
        gradient_slot(tensor, &mut f.types, &f.names),
        Ok(Some(GradientSlot::Tensor(tensor)))
    );
    let scalar = f.types.primitive(Primitive::Int);
    assert!(!differentiates(scalar, &f.types));
    assert_eq!(gradient_slot(scalar, &mut f.types, &f.names), Ok(None));
    // Records gain a slot in the ABI description but keep the tensor-only answer.
    assert!(!differentiates(f.model, &f.types));
    let slot = gradient_slot(f.model, &mut f.types, &f.names)
        .expect("model slot")
        .expect("record slot");
    let GradientSlot::Record { gradient, plan } = slot else {
        panic!("model parameter must plan a record gradient slot")
    };
    assert_eq!(
        f.paths(plan.selected),
        ["encoder.bias", "encoder.weight", "frozen"]
    );
    assert_eq!(
        f.paths(plan.forwarded),
        ["enabled", "integer_tensor", "step"]
    );
    assert!(plan.frozen.is_empty());
    let schema = f.schema().expect("model schema");
    let all = schema.select(&[vec![]], &f.types).expect("all floats");
    let expected = schema
        .gradient_type(&all, &mut f.types)
        .expect("gradient record");
    assert!(f.types.equals(gradient, expected));
}

#[test]
fn companion_gradient_slot_with_explicit_selection_freezes_the_rest() {
    let mut f = Fixture::new();
    let slot = gradient_slot_with_selection(f.model, &[vec![f.encoder]], &mut f.types, &f.names)
        .expect("model slot")
        .expect("record slot");
    let GradientSlot::Record { plan, .. } = slot else {
        panic!("model parameter must plan a record gradient slot")
    };
    assert_eq!(f.paths(plan.selected), ["encoder.bias", "encoder.weight"]);
    assert_eq!(f.paths(plan.frozen), ["frozen"]);
    assert_eq!(
        f.paths(plan.forwarded),
        ["enabled", "integer_tensor", "step"]
    );
}

#[test]
fn companion_gradient_slot_refuses_sparse_leaves_before_unsupported_type() {
    let mut f = Fixture::new();
    let shape = f.types.intern_index(IndexExpr::Literal(2));
    let sparse = f.types.intern(Type::Sparse(f.f32_ty, shape));
    let block = f.types.record([(f.weight, sparse)]);
    let model = f.types.record([(f.encoder, block)]);
    assert_eq!(
        gradient_slot(model, &mut f.types, &f.names),
        Err(ProjectionError::SparseGradientUnsettled {
            path: vec![f.encoder, f.weight]
        })
    );
    // Freezing the subtree must not bypass the unsettled sparse-gradient policy.
    assert_eq!(
        gradient_slot_with_selection(model, &[], &mut f.types, &f.names),
        Err(ProjectionError::SparseGradientUnsettled {
            path: vec![f.encoder, f.weight]
        })
    );
    assert_eq!(
        crate::companion_abi::gradient_slot_type_existing(model, &f.types, &f.names),
        Err(ProjectionError::SparseGradientUnsettled {
            path: vec![f.encoder, f.weight]
        })
    );
    // The schema alone still refuses the same leaf generically; the slot query names it.
    assert_eq!(
        RecordLeafSchema::extract(DefId(1), model, &f.types, &f.names),
        Err(ProjectionError::UnsupportedType {
            path: vec![f.encoder, f.weight],
            ty: sparse
        })
    );
    assert_eq!(
        RECORD_GRADIENT_SPARSE_UNSETTLED,
        "record_gradient_sparse_unsettled"
    );
}

#[test]
fn companion_abi_describe_plans_one_slot_per_differentiable_parameter() {
    use crate::BackwardCompanionAbi;
    let mut f = Fixture::new();
    let shape = f.types.intern_index(IndexExpr::Literal(2));
    let tensor = f.types.tensor_with_shape(f.f32_ty, shape);
    let scalar = f.types.primitive(Primitive::Int);
    let ret = f.types.unit();
    let abi =
        BackwardCompanionAbi::describe(&[tensor, scalar, f.model], ret, &mut f.types, &f.names)
            .expect("abi description");
    assert_eq!(abi.primal_params, vec![tensor, scalar, f.model]);
    // The tensor slot, then the record slot in declaration order; the scalar is
    // forwarded and contributes none.
    assert_eq!(abi.gradient_slots.len(), 2);
    assert_eq!(abi.gradient_slots[0], tensor);
    let slot = gradient_slot(f.model, &mut f.types, &f.names)
        .expect("model slot")
        .expect("record slot");
    let GradientSlot::Record { gradient, .. } = slot else {
        panic!("model parameter must plan a record gradient slot")
    };
    assert!(f.types.equals(abi.gradient_slots[1], gradient));
}

#[test]
fn companion_gradient_slot_existing_reads_the_planned_slot() -> Result<(), ProjectionError> {
    use crate::companion_abi::gradient_slot_type_existing;
    let mut f = Fixture::new();
    let shape = f.types.intern_index(IndexExpr::Literal(2));
    let tensor = f.types.tensor_with_shape(f.f32_ty, shape);
    assert_eq!(
        gradient_slot_type_existing(tensor, &f.types, &f.names)?,
        Some(tensor)
    );
    let scalar = f.types.primitive(Primitive::Int);
    assert_eq!(
        gradient_slot_type_existing(scalar, &f.types, &f.names)?,
        None
    );
    // The read-only form reports the default-selection slot the planning form
    // interned, so a phase holding an immutable table cannot disagree with the
    // semantic signature. An explicit selection freezes leaves and is a
    // different record type, read back through `gradient_slot_for_projection`.
    let planned = gradient_slot(f.model, &mut f.types, &f.names)
        .expect("model slot")
        .expect("record slot");
    let GradientSlot::Record { gradient, .. } = planned else {
        panic!("model parameter must plan a record gradient slot")
    };
    assert_eq!(
        gradient_slot_type_existing(f.model, &f.types, &f.names)?,
        Some(gradient)
    );
    // A sparse leaf keeps the planning identity through the read-only query.
    let sparse = f.types.intern(Type::Sparse(f.f32_ty, shape));
    let block = f.types.record([(f.weight, sparse)]);
    let model = f.types.record([(f.encoder, block)]);
    assert_eq!(
        gradient_slot_type_existing(model, &f.types, &f.names),
        Err(ProjectionError::SparseGradientUnsettled {
            path: vec![f.encoder, f.weight]
        })
    );
    Ok(())
}

#[test]
fn nested_type_alias_find_gradient_type_matches_planned_record_exactly()
-> Result<(), ProjectionError> {
    use crate::companion_abi::{gradient_slot_for_projection, gradient_slot_type_existing};

    let mut names = Interner::new();
    let w = names.intern("w");
    let b = names.intern("b");
    let v = names.intern("v");
    let enc = names.intern("enc");
    let inner = names.intern("inner");
    let inline = names.intern("inline");
    let step = names.intern("step");

    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dim = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim]));
    let tensor_ty = types.tensor_with_shape(f32_ty, shape);
    let int_ty = types.primitive(Primitive::Int);
    let vec_alias = types.intern(Type::Alias(DefId(10), tensor_ty));
    let step_alias = types.intern(Type::Alias(DefId(11), int_ty));

    // 2-level nested alias: `type Weights = record<w: tf32[2]>`,
    // `type Model = record<enc: Weights, step: int>`.
    let weights_body = types.record([(w, tensor_ty)]);
    let weights = types.intern(Type::Alias(DefId(1), weights_body));
    let model2_body = types.record([(enc, weights), (step, int_ty)]);
    let model2 = types.intern(Type::Alias(DefId(2), model2_body));

    // Before planning, the exact unaliased gradient record is absent —
    // `find_gradient_type` must NOT return `model2_body` (whose `enc` field is
    // still `Type::Alias(Weights)`).
    assert_eq!(gradient_slot_type_existing(model2, &types, &names)?, None);
    let GradientSlot::Record {
        gradient: grad2, ..
    } = gradient_slot(model2, &mut types, &names)?.expect("2-level record slot")
    else {
        panic!("expected record slot");
    };
    assert_ne!(grad2, model2_body);
    assert_eq!(
        gradient_slot_type_existing(model2, &types, &names)?,
        Some(grad2)
    );
    let schema2 = RecordLeafSchema::extract(DefId(20), model2, &types, &names)?;
    let proj2 = schema2.select(&[Vec::new()], &types)?;
    assert_eq!(proj2.find_gradient_type(&types)?, Some(grad2));
    let GradientSlot::Record {
        gradient: found2, ..
    } = gradient_slot_for_projection(model2, &proj2, &types)?.expect("projection slot")
    else {
        panic!("expected record slot");
    };
    assert_eq!(found2, grad2);

    // 3-level nested alias + mixed alias/inline + aliased tensor & scalar leaves:
    // `type Leaf = record<w: VecAlias>`,
    // `type Mid = record<inner: Leaf, b: tf32[2]>`,
    // `type Deep = record<enc: Mid, inline: record<v: tf32[2]>, step: StepAlias>`.
    let leaf_body = types.record([(w, vec_alias)]);
    let leaf = types.intern(Type::Alias(DefId(3), leaf_body));
    let mid_body = types.record([(inner, leaf), (b, tensor_ty)]);
    let mid = types.intern(Type::Alias(DefId(4), mid_body));
    let inline_rec = types.record([(v, tensor_ty)]);
    let deep_body = types.record([(enc, mid), (inline, inline_rec), (step, step_alias)]);
    let deep = types.intern(Type::Alias(DefId(5), deep_body));

    assert_eq!(gradient_slot_type_existing(deep, &types, &names)?, None);
    let GradientSlot::Record {
        gradient: grad3, ..
    } = gradient_slot(deep, &mut types, &names)?.expect("3-level record slot")
    else {
        panic!("expected record slot");
    };
    assert_ne!(grad3, deep_body);
    assert_eq!(
        gradient_slot_type_existing(deep, &types, &names)?,
        Some(grad3)
    );

    // Every nested record level in `grad3` must be an expanded `Type::Record`,
    // never a `Type::Alias`.
    let Type::Record(root_fields) = types.get(grad3) else {
        panic!("root gradient must be a record");
    };
    let Type::Record(mid_fields) = types.get(root_fields[&enc]) else {
        panic!("level-1 nested gradient field must be an expanded record");
    };
    let Type::Record(leaf_fields) = types.get(mid_fields[&inner]) else {
        panic!("level-2 nested gradient field must be an expanded record");
    };
    assert_eq!(leaf_fields[&w], tensor_ty);
    assert_eq!(mid_fields[&b], tensor_ty);
    let Type::Record(inline_fields) = types.get(root_fields[&inline]) else {
        panic!("mixed inline nested gradient field must be an expanded record");
    };
    assert_eq!(inline_fields[&v], tensor_ty);
    assert_eq!(root_fields[&step], step_alias);
    Ok(())
}
