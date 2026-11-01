//! A non-dynamic (`json`) source converting into a genus applies the declared
//! field defaults of a nested genus, not the zero value of its field type.

use crate::host::BufferHost;
use crate::value::MatrixValue;
use crate::{MapKey, Runner, RunnerError, Value};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::DefId;
use radix_lexer::{Interner, Span, Symbol};
use radix_mir::{
    MirConstant, MirConversion, MirConversionFlavor, MirNamedOperand, MirOperand, MirProgram,
    MirStructFieldDefaults, MirType, MirValidationContext,
};
use radix_types::{IndexExpr, IndexId, NumericWidth, Primitive, Type, TypeId, TypeTable};
use std::cell::RefCell;
use std::rc::Rc;

#[test]
fn nested_genus_field_absent_from_json_takes_its_declared_default() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let inner_field = interner.intern("inner");
    let count_field = interner.intern("count");
    let inner_def = DefId(41);
    let outer_def = DefId(42);
    let json = types.primitive(Primitive::Json);
    let numerus = types.primitive(Primitive::Numerus);
    let inner_ty = types.intern(Type::Struct(inner_def));
    let outer_ty = types.intern(Type::Struct(outer_def));
    let mut context = MirValidationContext::new(&types);
    context.struct_fields.insert(
        inner_def,
        [(count_field, MirType::semantic(numerus))]
            .into_iter()
            .collect(),
    );
    context.struct_fields.insert(
        outer_def,
        [(inner_field, MirType::semantic(inner_ty))]
            .into_iter()
            .collect(),
    );
    let program = MirProgram::new();
    let mut host = BufferHost::default();
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);

    let empty_inner = Value::Map(Rc::new(RefCell::new(FxHashMap::default())));
    let mut object = FxHashMap::default();
    object.insert(MapKey::Str("inner".to_owned()), empty_inner);
    let source = Value::Map(Rc::new(RefCell::new(object)));

    let converted = runner
        .eval_runtime_convert(
            &MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: MirType::semantic(json),
                target_ty: MirType::semantic(outer_ty),
                params: vec![],
                recovery: None,
                struct_defaults: vec![MirStructFieldDefaults {
                    def_id: inner_def,
                    fields: vec![MirNamedOperand {
                        name: count_field,
                        value: MirOperand::Constant(MirConstant::Int(5)),
                    }],
                }],
            },
            source,
            Span::default(),
        )
        .expect("json to genus conversion");

    let Value::Struct(def, outer) = converted else {
        panic!("expected a genus value, got {converted:?}");
    };
    assert_eq!(def, outer_def);
    let Some(Value::Struct(_, inner)) = outer.borrow().get(&inner_field).cloned() else {
        panic!("expected the nested genus value");
    };
    assert!(
        matches!(inner.borrow().get(&count_field), Some(Value::Int(5))),
        "nested field: {:?}",
        inner.borrow().get(&count_field)
    );
}

/// One `json`/`valor` source converting into a genus through the runner
/// seam, with the test's own interner so field symbols resolve to their wire
/// keys (a fresh interner would renumber them).
fn convert_genus(
    types: &TypeTable,
    context: &MirValidationContext<'_>,
    interner: &Interner,
    source_ty: TypeId,
    target_ty: TypeId,
    source: Value,
) -> Result<Value, RunnerError> {
    let program = MirProgram::new();
    let mut host = BufferHost::default();
    let mut runner = Runner::new(&program, context, types, interner, &mut host);
    runner.eval_runtime_convert(
        &MirConversion {
            store: None,
            flavor: MirConversionFlavor::Runtime,
            source_ty: MirType::semantic(source_ty),
            target_ty: MirType::semantic(target_ty),
            params: vec![],
            recovery: None,
            struct_defaults: vec![],
        },
        source,
        Span::default(),
    )
}

/// The genus shape the JSON extraction tests share: `Leaf { ratio: f64 }` and
/// `Outer { gamma: f64, cells: int, note: f64 optional, leaf: Leaf, leaves:
/// list<Leaf>, index: map<string, Leaf> }`, matching the metadata a real
/// lowering records (`note` is optional; every other field is required).
struct JsonGenusShape {
    json: TypeId,
    valor: TypeId,
    outer: TypeId,
    outer_def: DefId,
    fractus: TypeId,
    numerus: TypeId,
    leaf_ty: TypeId,
    leaves_ty: TypeId,
    index_ty: TypeId,
}

fn json_genus_shape(types: &mut TypeTable) -> JsonGenusShape {
    let leaf_def = DefId(61);
    let outer_def = DefId(62);
    let json = types.primitive(Primitive::Json);
    let valor = types.primitive(Primitive::Valor);
    let fractus = types.primitive(Primitive::Fractus);
    let numerus = types.primitive(Primitive::Numerus);
    let textus = types.primitive(Primitive::Textus);
    let leaf_ty = types.intern(Type::Struct(leaf_def));
    let leaves_ty = types.intern(Type::Array(leaf_ty));
    let index_ty = types.intern(Type::Map(textus, leaf_ty));
    let outer = types.intern(Type::Struct(outer_def));
    JsonGenusShape {
        json,
        valor,
        outer,
        outer_def,
        fractus,
        numerus,
        leaf_ty,
        leaves_ty,
        index_ty,
    }
}

/// The runner metadata for [`json_genus_shape`]: field types for both genera
/// and the `optional` set a real lowering records (`note`; every other field
/// is required).
fn json_genus_context<'a>(
    types: &'a TypeTable,
    interner: &Interner,
    shape: &JsonGenusShape,
) -> MirValidationContext<'a> {
    let gamma = interner.lookup("gamma").expect("gamma interned");
    let cells = interner.lookup("cells").expect("cells interned");
    let note = interner.lookup("note").expect("note interned");
    let leaf = interner.lookup("leaf").expect("leaf interned");
    let leaves = interner.lookup("leaves").expect("leaves interned");
    let index = interner.lookup("index").expect("index interned");
    let ratio = interner.lookup("ratio").expect("ratio interned");
    let leaf_def = DefId(61);
    let outer_def = DefId(62);
    let mut context = MirValidationContext::new(types);
    context.struct_fields.insert(
        leaf_def,
        [(ratio, MirType::semantic(shape.fractus))]
            .into_iter()
            .collect(),
    );
    let mut outer_fields = FxHashMap::default();
    outer_fields.insert(gamma, MirType::semantic(shape.fractus));
    outer_fields.insert(cells, MirType::semantic(shape.numerus));
    outer_fields.insert(note, MirType::semantic(shape.fractus));
    outer_fields.insert(leaf, MirType::semantic(shape.leaf_ty));
    outer_fields.insert(leaves, MirType::semantic(shape.leaves_ty));
    outer_fields.insert(index, MirType::semantic(shape.index_ty));
    context.struct_fields.insert(outer_def, outer_fields);
    context
        .optional_struct_fields
        .insert(outer_def, [note].into_iter().collect());
    context
}

/// A JSON object value from `(key, value)` pairs.
fn json_object(pairs: &[(&str, Value)]) -> Value {
    let mut map = FxHashMap::default();
    for (key, value) in pairs {
        map.insert(MapKey::Str((*key).to_owned()), value.clone());
    }
    Value::Map(Rc::new(RefCell::new(map)))
}

/// The complete happy-path document for [`json_genus_shape`], with `gamma`
/// and `cells` overridable so each rejection test changes exactly one field.
fn json_genus_document(gamma: Value, cells: Value) -> Value {
    json_object(&[
        ("gamma", gamma),
        ("cells", cells),
        ("leaf", json_object(&[("ratio", Value::Float(1.5))])),
        (
            "leaves",
            Value::Array(Rc::new(RefCell::new(vec![
                json_object(&[("ratio", Value::Float(2.5))]),
                json_object(&[("ratio", Value::Float(3.5))]),
            ]))),
        ),
        (
            "index",
            json_object(&[("k", json_object(&[("ratio", Value::Float(4.5))]))]),
        ),
    ])
}

/// Intern the field names of [`json_genus_shape`] so the test's interner
/// resolves the same symbols the context metadata records.
fn intern_json_genus_names(interner: &mut Interner) {
    for name in ["gamma", "cells", "note", "leaf", "leaves", "index", "ratio"] {
        interner.intern(name);
    }
}

#[test]
fn json_genus_decodes_nested_genera_lists_and_maps() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    intern_json_genus_names(&mut interner);
    let shape = json_genus_shape(&mut types);
    let context = json_genus_context(&types, &interner, &shape);

    let converted = convert_genus(
        &types,
        &context,
        &interner,
        shape.json,
        shape.outer,
        json_genus_document(Value::Float(1.4), Value::Int(100)),
    )
    .expect("json to genus conversion");

    let Value::Struct(def, outer) = converted else {
        panic!("expected a genus value, got {converted:?}");
    };
    assert_eq!(def, shape.outer_def);
    let gamma = interner.lookup("gamma").unwrap();
    let leaf = interner.lookup("leaf").unwrap();
    let leaves = interner.lookup("leaves").unwrap();
    let index = interner.lookup("index").unwrap();
    let ratio = interner.lookup("ratio").unwrap();
    let outer = outer.borrow();
    assert!(
        matches!(outer.get(&gamma), Some(Value::Float(1.4))),
        "gamma: {:?}",
        outer.get(&gamma)
    );
    let Some(Value::Struct(_, leaf_value)) = outer.get(&leaf).cloned() else {
        panic!("expected the nested genus value");
    };
    assert!(
        matches!(leaf_value.borrow().get(&ratio), Some(Value::Float(1.5))),
        "ratio: {:?}",
        leaf_value.borrow().get(&ratio)
    );
    let Some(Value::Array(leaves_value)) = outer.get(&leaves).cloned() else {
        panic!("expected the leaves lista");
    };
    assert_eq!(leaves_value.borrow().len(), 2);
    let Some(Value::Map(index_value)) = outer.get(&index).cloned() else {
        panic!("expected the index tabula");
    };
    assert!(
        matches!(
            index_value.borrow().get(&MapKey::Str("k".to_owned())),
            Some(Value::Struct(_, _))
        ),
        "index entries must be genus values"
    );
}

/// Replace one `("key", value)` member of a JSON object document.
fn set_field(document: &mut Value, key: &str, value: Value) {
    let Value::Map(map) = document else {
        panic!("expected a json object");
    };
    map.borrow_mut().insert(MapKey::Str(key.to_owned()), value);
}

/// Remove one member of a JSON object document.
fn remove_field(document: &mut Value, key: &str) {
    let Value::Map(map) = document else {
        panic!("expected a json object");
    };
    map.borrow_mut().remove(&MapKey::Str(key.to_owned()));
}

#[test]
fn json_genus_missing_required_field_fails_at_every_depth() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    intern_json_genus_names(&mut interner);
    let shape = json_genus_shape(&mut types);
    let context = json_genus_context(&types, &interner, &shape);

    // Each case is the complete happy-path document with exactly one field
    // emptied or removed, so the failure is attributable to that depth.
    let mut nested_genus = json_genus_document(Value::Float(1.4), Value::Int(100));
    set_field(&mut nested_genus, "leaf", json_object(&[]));
    let mut list_element = json_genus_document(Value::Float(1.4), Value::Int(100));
    set_field(
        &mut list_element,
        "leaves",
        Value::Array(Rc::new(RefCell::new(vec![
            json_object(&[("ratio", Value::Float(2.5))]),
            json_object(&[]),
        ]))),
    );
    let mut map_value = json_genus_document(Value::Float(1.4), Value::Int(100));
    set_field(
        &mut map_value,
        "index",
        json_object(&[("k", json_object(&[]))]),
    );
    let mut top_level = json_genus_document(Value::Float(1.4), Value::Int(100));
    remove_field(&mut top_level, "cells");
    let cases: [(&str, Value); 4] = [
        ("top level", top_level),
        ("nested genus", nested_genus),
        ("list element", list_element),
        ("map value", map_value),
    ];
    for (label, document) in cases {
        let result = convert_genus(
            &types,
            &context,
            &interner,
            shape.json,
            shape.outer,
            document,
        );
        assert!(result.is_err(), "{label}: missing required field must fail");
    }
}

#[test]
fn json_genus_fields_do_not_coerce_strings_booleans_or_fractional_floats() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    intern_json_genus_names(&mut interner);
    let shape = json_genus_shape(&mut types);
    let context = json_genus_context(&types, &interner, &shape);

    let string_for_f64 = json_genus_document(Value::Str("1.4".to_owned()), Value::Int(100));
    let bool_for_int = json_genus_document(Value::Float(1.4), Value::Bool(true));
    let float_for_int = json_genus_document(Value::Float(1.4), Value::Float(100.5));
    let numeric_string_in_list = json_object(&[
        ("gamma", Value::Float(1.4)),
        ("cells", Value::Int(100)),
        ("leaf", json_object(&[("ratio", Value::Float(1.5))])),
        (
            "leaves",
            Value::Array(Rc::new(RefCell::new(vec![
                json_object(&[("ratio", Value::Str("2.5".to_owned()))]),
                json_object(&[("ratio", Value::Float(3.5))]),
            ]))),
        ),
        (
            "index",
            json_object(&[("k", json_object(&[("ratio", Value::Float(4.5))]))]),
        ),
    ]);
    for (label, document) in [
        ("numeric string for fractus", string_for_f64),
        ("boolean for numerus", bool_for_int),
        ("fractional float for numerus", float_for_int),
        ("numeric string in a list element", numeric_string_in_list),
    ] {
        let result = convert_genus(
            &types,
            &context,
            &interner,
            shape.json,
            shape.outer,
            document,
        );
        assert!(
            result.is_err(),
            "{label}: dynamic extraction must not coerce"
        );
    }
}

#[test]
fn json_genus_integer_field_widens_into_fractus() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    intern_json_genus_names(&mut interner);
    let shape = json_genus_shape(&mut types);
    let context = json_genus_context(&types, &interner, &shape);

    let document = json_genus_document(Value::Int(2), Value::Int(100));
    let converted = convert_genus(
        &types,
        &context,
        &interner,
        shape.json,
        shape.outer,
        document,
    )
    .expect("an integer payload widens into a fractus field");
    let Value::Struct(_, outer) = converted else {
        panic!("expected a genus value");
    };
    let gamma = interner.lookup("gamma").unwrap();
    assert!(
        matches!(outer.borrow().get(&gamma), Some(Value::Float(2.0))),
        "gamma: {:?}",
        outer.borrow().get(&gamma)
    );
}

#[test]
fn json_and_valor_missing_field_policies_stay_distinct() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    intern_json_genus_names(&mut interner);
    let shape = json_genus_shape(&mut types);
    let context = json_genus_context(&types, &interner, &shape);

    // The same complete document with `cells` missing: the JSON policy fails
    // the conversion (a required field), while the valor policy zero-fills
    // the defaultable numerus slot, as `docs/design/conversio-valor.md`
    // records.
    let mut cells_missing = json_genus_document(Value::Float(1.4), Value::Int(100));
    let Value::Map(map) = &mut cells_missing else {
        panic!("expected a json object");
    };
    map.borrow_mut().remove(&MapKey::Str("cells".to_owned()));

    let json_result = convert_genus(
        &types,
        &context,
        &interner,
        shape.json,
        shape.outer,
        cells_missing.clone(),
    );
    assert!(
        json_result.is_err(),
        "json: a missing required field must fail"
    );

    let valor_result = convert_genus(
        &types,
        &context,
        &interner,
        shape.valor,
        shape.outer,
        cells_missing,
    )
    .expect("valor: a defaultable field zero-fills");
    let Value::Struct(_, outer) = valor_result else {
        panic!("expected a genus value");
    };
    let cells = interner.lookup("cells").unwrap();
    assert!(
        matches!(outer.borrow().get(&cells), Some(Value::Int(0))),
        "cells: {:?}",
        outer.borrow().get(&cells)
    );
}

/// Run one `↦` conversion through the target-directed runner seam.
fn convert_register(
    types: &TypeTable,
    context: &MirValidationContext<'_>,
    source_ty: TypeId,
    target_ty: TypeId,
    source: Value,
) -> Result<Value, RunnerError> {
    let interner = Interner::new();
    let program = MirProgram::new();
    let mut host = BufferHost::default();
    let mut runner = Runner::new(&program, context, types, &interner, &mut host);
    runner.eval_runtime_convert(
        &MirConversion {
            store: None,
            flavor: MirConversionFlavor::Runtime,
            source_ty: MirType::semantic(source_ty),
            target_ty: MirType::semantic(target_ty),
            params: vec![],
            recovery: None,
            struct_defaults: vec![],
        },
        source,
        Span::default(),
    )
}

fn f32_element(types: &mut TypeTable) -> TypeId {
    types.sized_numeric(Primitive::Fractus, NumericWidth::F32)
}

fn literal_shape(types: &mut TypeTable, dims: &[u64]) -> IndexId {
    let dims = dims
        .iter()
        .map(|dim| types.intern_index(IndexExpr::Literal(*dim)))
        .collect();
    types.intern_index(IndexExpr::Tuple(dims))
}

fn matrix_2x2(values: [f64; 4]) -> Value {
    Value::Matrix(Rc::new(RefCell::new(MatrixValue {
        rows: 2,
        columns: 2,
        data: values.into_iter().map(Value::Float).collect(),
    })))
}

fn tensor_shape_and_values(value: Value) -> (Vec<i64>, Vec<Value>) {
    let Value::Tensor(tensor) = value else {
        panic!("expected a tensor, got {value:?}");
    };
    let tensor = tensor.borrow();
    let values = tensor
        .logical_values()
        .unwrap_or_else(|| panic!("tensor must expose logical values"));
    (tensor.shape.clone(), values)
}

#[test]
fn matrix_to_tensor_keeps_row_major_shape_and_values() {
    let mut types = TypeTable::new();
    let element = f32_element(&mut types);
    let shape = literal_shape(&mut types, &[2, 2]);
    let matrix_ty = types.matrix_with_shape(element, shape);
    let tensor_ty = types.tensor_with_shape(element, shape);
    let context = MirValidationContext::new(&types);

    let converted = convert_register(
        &types,
        &context,
        matrix_ty,
        tensor_ty,
        matrix_2x2([1.0, 2.0, 3.0, 4.0]),
    )
    .expect("matrix<f32, [2, 2]> to tensor<f32, [2, 2]>");

    let (shape, values) = tensor_shape_and_values(converted);
    assert_eq!(shape, vec![2, 2]);
    assert_eq!(
        values,
        vec![
            Value::Float(1.0),
            Value::Float(2.0),
            Value::Float(3.0),
            Value::Float(4.0),
        ]
    );
}

#[test]
fn vector_to_tensor_keeps_lanes_in_order() {
    let mut types = TypeTable::new();
    let element = f32_element(&mut types);
    let width = types.intern_index(IndexExpr::Literal(3));
    let vector_ty = types.vector_with_width(element, width);
    let shape = literal_shape(&mut types, &[3]);
    let tensor_ty = types.tensor_with_shape(element, shape);
    let context = MirValidationContext::new(&types);

    let converted = convert_register(
        &types,
        &context,
        vector_ty,
        tensor_ty,
        Value::Vector(Rc::new(RefCell::new(vec![
            Value::Float(1.0),
            Value::Float(2.0),
            Value::Float(3.0),
        ]))),
    )
    .expect("vector<f32, size 3> to tensor<f32, [3]>");

    let (shape, values) = tensor_shape_and_values(converted);
    assert_eq!(shape, vec![3]);
    assert_eq!(
        values,
        vec![Value::Float(1.0), Value::Float(2.0), Value::Float(3.0)]
    );
}

#[test]
fn matrix_to_lista_flattens_row_major() {
    let mut types = TypeTable::new();
    let element = f32_element(&mut types);
    let shape = literal_shape(&mut types, &[2, 2]);
    let matrix_ty = types.matrix_with_shape(element, shape);
    let lista_ty = types.intern(Type::Array(element));
    let context = MirValidationContext::new(&types);

    let converted = convert_register(
        &types,
        &context,
        matrix_ty,
        lista_ty,
        matrix_2x2([1.0, 2.0, 3.0, 4.0]),
    )
    .expect("matrix<f32, [2, 2]> to lista<f32>");

    let Value::Array(items) = converted else {
        panic!("expected a lista, got {converted:?}");
    };
    assert_eq!(
        items.borrow().as_slice(),
        &[
            Value::Float(1.0),
            Value::Float(2.0),
            Value::Float(3.0),
            Value::Float(4.0),
        ]
    );
}

#[test]
fn matrix_to_tensor_of_mismatched_literal_shape_fails_without_recovery() {
    let mut types = TypeTable::new();
    let element = f32_element(&mut types);
    let matrix_shape = literal_shape(&mut types, &[2, 2]);
    let target_shape = literal_shape(&mut types, &[5]);
    let matrix_ty = types.matrix_with_shape(element, matrix_shape);
    let tensor_ty = types.tensor_with_shape(element, target_shape);
    let context = MirValidationContext::new(&types);

    let result = convert_register(
        &types,
        &context,
        matrix_ty,
        tensor_ty,
        matrix_2x2([1.0, 2.0, 3.0, 4.0]),
    );

    assert!(
        result.is_err(),
        "a 2x2 matrix must not become a five-cell rank-1 tensor: {result:?}"
    );
}

/// The runner metadata for a one-field genus whose declared field type is
/// `field_ty`, so a JSON document `{"ratio": …}` decodes into that field.
/// Callers intern `ratio` and intern the genus before the context borrows
/// the type table.
fn single_field_genus<'a>(
    types: &'a TypeTable,
    ratio: Symbol,
    def: DefId,
    field_ty: TypeId,
) -> MirValidationContext<'a> {
    let mut context = MirValidationContext::new(types);
    context.struct_fields.insert(
        def,
        [(ratio, MirType::semantic(field_ty))].into_iter().collect(),
    );
    context
}

/// 16777217 is not a binary32 value: the static `↦ f32` slot rounds it to
/// 2^24, and a dynamic decode must land on the same cell.
fn f32_slot_value() -> f64 {
    f64::from(16777217.0_f64 as f32)
}

#[test]
fn json_genus_f32_field_rounds_exactly_as_the_static_path() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let ratio = interner.intern("ratio");
    let f32_ty = types.sized_numeric(Primitive::Fractus, NumericWidth::F32);
    let f64_ty = types.primitive(Primitive::Fractus);
    let json = types.primitive(Primitive::Json);
    let genus = types.intern(Type::Struct(DefId(71)));
    let context = single_field_genus(&types, ratio, DefId(71), f32_ty);

    for (label, payload) in [
        ("float payload", Value::Float(16777217.0)),
        ("integer payload", Value::Int(16777217)),
    ] {
        let converted = convert_genus(
            &types,
            &context,
            &interner,
            json,
            genus,
            json_object(&[("ratio", payload)]),
        )
        .unwrap_or_else(|error| panic!("{label}: json to genus conversion failed: {error:?}"));
        let Value::Struct(_, fields) = converted else {
            panic!("{label}: expected a genus value");
        };
        let Some(Value::Float(stored)) = fields.borrow().get(&ratio).cloned() else {
            panic!("{label}: expected the f32 field");
        };
        assert_eq!(stored, f32_slot_value(), "{label}: the f32 slot must round");

        // Widening read-back: the rounded binary32 cell widens to f64
        // unchanged, so the decode — not the read — did the rounding.
        let widened = convert_register(&types, &context, f32_ty, f64_ty, Value::Float(stored))
            .expect("f32 widens into f64");
        assert_eq!(widened, Value::Float(f32_slot_value()));
    }
}

#[test]
fn valor_to_sized_fractus_rounds_exactly_as_the_static_path() {
    let mut types = TypeTable::new();
    let valor = types.primitive(Primitive::Valor);
    let f64_ty = types.primitive(Primitive::Fractus);
    let f16_ty = types.sized_numeric(Primitive::Fractus, NumericWidth::F16);
    let bf16_ty = types.sized_numeric(Primitive::Fractus, NumericWidth::BF16);
    let f32_ty = types.sized_numeric(Primitive::Fractus, NumericWidth::F32);
    let context = MirValidationContext::new(&types);

    // The dynamic row and the static `↦ fractus<W>` row must land on the
    // same cell for every payload and every float width.
    for width in [f16_ty, bf16_ty, f32_ty] {
        for (label, payload) in [
            ("integer payload", Value::Int(16777217)),
            ("float payload", Value::Float(16777217.0)),
            ("exact payload", Value::Float(1.25)),
        ] {
            let static_row = convert_register(&types, &context, f64_ty, width, payload.clone())
                .unwrap_or_else(|error| panic!("{label}: static ↦ fractus failed: {error:?}"));
            let dynamic_row = convert_register(&types, &context, valor, width, payload)
                .unwrap_or_else(|error| panic!("{label}: valor ↦ fractus failed: {error:?}"));
            assert_eq!(dynamic_row, static_row, "{label}");
        }
    }

    // Grounding: 16777217 rounds to 2^24 at the f32 slot, never to itself.
    let converted = convert_register(&types, &context, valor, f32_ty, Value::Int(16777217))
        .expect("valor to f32");
    assert_eq!(converted, Value::Float(f32_slot_value()));
    assert_ne!(converted, Value::Float(16777217.0));
}

#[test]
fn json_genus_alias_field_decodes_as_its_target() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let ratio = interner.intern("ratio");
    let fractus = types.primitive(Primitive::Fractus);
    let alias = types.intern(Type::Alias(DefId(9_100), fractus));
    let json = types.primitive(Primitive::Json);
    let genus = types.intern(Type::Struct(DefId(72)));
    let context = single_field_genus(&types, ratio, DefId(72), alias);

    let converted = convert_genus(
        &types,
        &context,
        &interner,
        json,
        genus,
        json_object(&[("ratio", Value::Float(1.5))]),
    )
    .expect("an alias field decodes as its target type");
    let Value::Struct(_, fields) = converted else {
        panic!("expected a genus value");
    };
    assert!(
        matches!(fields.borrow().get(&ratio), Some(Value::Float(1.5))),
        "alias field: {:?}",
        fields.borrow().get(&ratio)
    );
}

#[test]
fn json_genus_nullable_fields_decode_values_null_and_absence_for_each_carrier() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let value_field = interner.intern("value");
    let numerus = types.primitive(Primitive::Numerus);
    let nihil = types.primitive(Primitive::Nihil);
    let json = types.primitive(Primitive::Json);
    let genus = types.intern(Type::Struct(DefId(73)));
    let option = types.option(numerus);
    let alias = types.intern(Type::Alias(DefId(7_300), option));
    let nullable_union = types.intern(Type::Union(vec![numerus, nihil]));
    let union_alias = types.intern(Type::Alias(DefId(7_301), nullable_union));
    let alias_chain = types.intern(Type::Alias(DefId(7_302), union_alias));
    let payload_alias = types.intern(Type::Alias(DefId(7_303), numerus));
    let nihil_alias = types.intern(Type::Alias(DefId(7_304), nihil));
    let aliased_members = types.intern(Type::Union(vec![nihil_alias, payload_alias]));

    for (label, field_ty) in [
        ("option", option),
        ("alias of option", alias),
        ("nullable union", nullable_union),
        ("alias chain of nullable union", alias_chain),
        ("nullable union of aliases", aliased_members),
    ] {
        let context = single_field_genus(&types, value_field, DefId(73), field_ty);

        for (case, source, expected) in [
            (
                "present value",
                json_object(&[("value", Value::Int(8))]),
                Value::Int(8),
            ),
            (
                "explicit null",
                json_object(&[("value", Value::Nil)]),
                Value::Nil,
            ),
            ("absent", json_object(&[]), Value::Nil),
        ] {
            let converted = convert_genus(&types, &context, &interner, json, genus, source)
                .unwrap_or_else(|error| panic!("{label} {case}: {error:?}"));
            let Value::Struct(_, fields) = converted else {
                panic!("{label} {case}: expected genus");
            };
            assert_eq!(
                fields.borrow().get(&value_field),
                Some(&expected),
                "{label} {case}"
            );
        }

        let invalid = convert_genus(
            &types,
            &context,
            &interner,
            json,
            genus,
            json_object(&[("value", Value::Str("not a number".to_owned()))]),
        );
        assert!(
            invalid.is_err(),
            "{label}: invalid present payload must fail"
        );
    }
}

#[test]
fn json_genus_alias_of_nihil_accepts_null_and_absence_only() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let field = interner.intern("value");
    let nihil = types.primitive(Primitive::Nihil);
    let alias = types.intern(Type::Alias(DefId(7_500), nihil));
    let alias_chain = types.intern(Type::Alias(DefId(7_501), alias));
    let json = types.primitive(Primitive::Json);
    let genus = types.intern(Type::Struct(DefId(77)));
    let context = single_field_genus(&types, field, DefId(77), alias_chain);

    for source in [json_object(&[]), json_object(&[("value", Value::Nil)])] {
        let converted = convert_genus(&types, &context, &interner, json, genus, source)
            .expect("an alias of nihil retains the nihil missing-field policy");
        let Value::Struct(_, fields) = converted else {
            panic!("expected genus");
        };
        assert_eq!(fields.borrow().get(&field), Some(&Value::Nil));
    }
    assert!(
        convert_genus(
            &types,
            &context,
            &interner,
            json,
            genus,
            json_object(&[("value", Value::Int(1))]),
        )
        .is_err()
    );
}

#[test]
fn json_genus_decodes_nullable_values_inside_nested_genera_and_containers() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let amount = interner.intern("amount");
    let leaf = interner.intern("leaf");
    let maybe_leaf = interner.intern("maybe_leaf");
    let values = interner.intern("values");
    let lookup = interner.intern("lookup");
    let numerus = types.primitive(Primitive::Numerus);
    let textus = types.primitive(Primitive::Textus);
    let json = types.primitive(Primitive::Json);
    let nihil = types.primitive(Primitive::Nihil);
    let leaf_def = DefId(74);
    let outer_def = DefId(75);
    let leaf_ty = types.intern(Type::Struct(leaf_def));
    let option_num = types.option(numerus);
    let union_num = types.intern(Type::Union(vec![numerus, nihil]));
    let alias_num = types.intern(Type::Alias(DefId(7_400), union_num));
    let option_leaf = types.option(leaf_ty);
    let union_leaf = types.intern(Type::Union(vec![nihil, leaf_ty]));
    let alias_leaf = types.intern(Type::Alias(DefId(7_401), union_leaf));

    for (nullable_num, nullable_leaf) in [
        (option_num, option_leaf),
        (union_num, union_leaf),
        (alias_num, alias_leaf),
    ] {
        let leaves_ty = types.array(nullable_leaf);
        let leaves = interner.intern("leaves");
        let values_ty = types.intern(Type::Array(nullable_num));
        let lookup_ty = types.intern(Type::Map(textus, nullable_num));
        let outer_ty = types.intern(Type::Struct(outer_def));

        let mut context = MirValidationContext::new(&types);
        context.struct_fields.insert(
            leaf_def,
            [(amount, MirType::semantic(nullable_num))]
                .into_iter()
                .collect(),
        );
        context.struct_fields.insert(
            outer_def,
            [
                (leaf, MirType::semantic(leaf_ty)),
                (leaves, MirType::semantic(leaves_ty)),
                (maybe_leaf, MirType::semantic(nullable_leaf)),
                (values, MirType::semantic(values_ty)),
                (lookup, MirType::semantic(lookup_ty)),
            ]
            .into_iter()
            .collect(),
        );

        let source = json_object(&[
            ("leaf", json_object(&[])),
            ("maybe_leaf", Value::Nil),
            (
                "leaves",
                Value::Array(Rc::new(RefCell::new(vec![
                    json_object(&[("amount", Value::Int(9))]),
                    Value::Nil,
                ]))),
            ),
            (
                "values",
                Value::Array(Rc::new(RefCell::new(vec![Value::Int(2), Value::Nil]))),
            ),
            (
                "lookup",
                json_object(&[("empty", Value::Nil), ("present", Value::Int(3))]),
            ),
        ]);
        let converted = convert_genus(&types, &context, &interner, json, outer_ty, source)
            .expect("nested and container-held nullable values decode");
        let Value::Struct(_, fields) = converted else {
            panic!("expected outer genus");
        };
        let fields = fields.borrow();
        let Some(Value::Struct(_, leaf_fields)) = fields.get(&leaf).cloned() else {
            panic!("expected nested leaf genus");
        };
        assert_eq!(leaf_fields.borrow().get(&amount), Some(&Value::Nil));
        assert!(matches!(fields.get(&maybe_leaf), Some(Value::Nil)));
        let Some(Value::Array(leaf_items)) = fields.get(&leaves) else {
            panic!("expected nullable genus list");
        };
        let leaf_items = leaf_items.borrow();
        let Value::Struct(_, leaf_fields) = &leaf_items[0] else {
            panic!("expected present nullable genus");
        };
        assert_eq!(leaf_fields.borrow().get(&amount), Some(&Value::Int(9)));
        assert_eq!(leaf_items[1], Value::Nil);
        let Some(Value::Array(array)) = fields.get(&values).cloned() else {
            panic!("expected nullable list");
        };
        assert_eq!(array.borrow().as_slice(), &[Value::Int(2), Value::Nil]);
        let Some(Value::Map(map)) = fields.get(&lookup).cloned() else {
            panic!("expected nullable map");
        };
        assert_eq!(
            map.borrow().get(&MapKey::Str("empty".to_owned())),
            Some(&Value::Nil)
        );
        assert_eq!(
            map.borrow().get(&MapKey::Str("present".to_owned())),
            Some(&Value::Int(3))
        );
    }
}

#[test]
fn json_genus_invalid_nullable_container_payload_fails_as_one_conversion() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let values = interner.intern("values");
    let numerus = types.primitive(Primitive::Numerus);
    let json = types.primitive(Primitive::Json);
    let nullable_num = types.option(numerus);
    let nihil = types.primitive(Primitive::Nihil);
    let nullable_union = types.intern(Type::Union(vec![numerus, nihil]));
    let alias = types.intern(Type::Alias(DefId(7_600), nullable_union));
    let textus = types.primitive(Primitive::Textus);
    let genus = types.intern(Type::Struct(DefId(76)));

    for element in [nullable_num, nullable_union, alias] {
        let array_ty = types.array(element);
        let map_ty = types.intern(Type::Map(textus, element));
        for field_ty in [array_ty, map_ty] {
            let context = single_field_genus(&types, values, DefId(76), field_ty);
            let invalid = || {
                let payload = if field_ty == array_ty {
                    Value::Array(Rc::new(RefCell::new(vec![
                        Value::Int(1),
                        Value::Nil,
                        Value::Str("bad".to_owned()),
                    ])))
                } else {
                    json_object(&[
                        ("present", Value::Int(1)),
                        ("null", Value::Nil),
                        ("invalid", Value::Str("bad".to_owned())),
                    ])
                };
                json_object(&[("values", payload)])
            };
            let source = invalid();
            let result = convert_genus(&types, &context, &interner, json, genus, source.clone());
            assert!(
                result.is_err(),
                "invalid nullable payload must fail the whole conversion"
            );
            assert_eq!(
                source,
                invalid(),
                "failed extraction must not mutate its input"
            );
        }
    }
}

#[test]
fn lista_conversio_to_queue_and_stack_preserves_order() {
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Numerus);
    let lista_ty = types.intern(Type::Array(element));
    let queue_ty = types.intern(Type::Queue(element));
    let stack_ty = types.intern(Type::Stack(element));
    let copia_ty = types.intern(Type::Set(element));
    let context = MirValidationContext::new(&types);

    let items = || {
        Value::Array(Rc::new(RefCell::new(vec![
            Value::Int(1),
            Value::Int(2),
            Value::Int(3),
        ])))
    };

    // queue FIFO and stack top-last both keep the lista carrier order; the
    // runtime carrier is the shared array cell either way.
    for target in [queue_ty, stack_ty] {
        let converted = convert_register(&types, &context, lista_ty, target, items())
            .expect("lista conversio into queue/stack");
        let Value::Array(out) = converted else {
            panic!("expected an array carrier, got {converted:?}");
        };
        assert_eq!(
            out.borrow().as_slice(),
            &[Value::Int(1), Value::Int(2), Value::Int(3)]
        );
    }

    let from_copia = convert_register(
        &types,
        &context,
        copia_ty,
        queue_ty,
        Value::Set(Rc::new(RefCell::new(FxHashSet::default()))),
    );
    assert!(
        from_copia.is_err(),
        "a copia source must keep failing closed: {from_copia:?}"
    );
}
