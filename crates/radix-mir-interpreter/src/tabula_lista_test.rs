//! Runner pins for `tabula<K, V> ↦ lista<T>` (rn-tab).
//!
//! The law (conversion-collection-coverage goal, Tier 1; Rust, TS and LLVM
//! agree): the target element type picks the projection. `lista<K>` is the
//! keys, `lista<V>` is the values. When `K` and `V` are the same type the keys
//! win (both Rust and LLVM test the key type first). Order is unspecified, so
//! these pins compare as multisets.

use super::*;
use handroll::{FxHashMap, FxHashSet};
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBlockId, MirFunction, MirFunctionId, MirProgram, MirType, MirValidationContext,
};
use radix_types::{Primitive, Type, TypeId, TypeTable};

fn tabula_to_list(
    key: Primitive,
    value: Primitive,
    target_element: Primitive,
    entries: Vec<(MapKey, Value)>,
) -> Result<Vec<Value>, RunnerError> {
    let mut type_table = TypeTable::new();
    let key = type_table.primitive(key);
    let value = type_table.primitive(value);
    let element = type_table.primitive(target_element);
    let map = type_table.map(key, value);
    let interner = Interner::new();
    let context = MirValidationContext::new(&type_table);
    let mut program = MirProgram::new();
    program.functions.push(MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![],
        return_ty: MirType::semantic(TypeId(0)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    });
    let mut host = crate::host::BufferHost::default();
    let mut runner = crate::Runner::new(&program, &context, &type_table, &interner, &mut host);
    let fn0 = program.functions.first().unwrap();
    runner.push_frame(fn0.id, MirBlockId(0));
    let mut table = FxHashMap::default();
    table.extend(entries);
    let result = runner.convert_to_array(
        Value::Map(Rc::new(RefCell::new(table))),
        map,
        element,
        None,
        &[],
        Span::default(),
    )?;
    let Value::Array(items) = result else {
        panic!("expected lista, got {result:?}");
    };
    let mut items = items.borrow().clone();
    items.sort_by_key(|item| format!("{item:?}"));
    Ok(items)
}

fn int_to_text() -> Vec<(MapKey, Value)> {
    vec![
        (MapKey::UInt(5), Value::Str("x".into())),
        (MapKey::UInt(9), Value::Str("y".into())),
    ]
}

fn text_to_int() -> Vec<(MapKey, Value)> {
    vec![
        (MapKey::Str("a".into()), Value::Int(1)),
        (MapKey::Str("b".into()), Value::Int(2)),
    ]
}

fn copia_to_list(
    types: &mut TypeTable,
    element: TypeId,
    keys: Vec<MapKey>,
) -> Result<Vec<Value>, RunnerError> {
    let source = types.intern(Type::Set(element));
    let context = MirValidationContext::new(types);
    let interner = Interner::new();
    let program = MirProgram::new();
    let mut host = crate::host::BufferHost::default();
    let mut runner = crate::Runner::new(&program, &context, types, &interner, &mut host);
    let value = Value::Set(Rc::new(RefCell::new(
        keys.into_iter().collect::<FxHashSet<_>>(),
    )));
    let result = runner.convert_to_array(value, source, element, None, &[], Span::default())?;
    let Value::Array(items) = result else {
        panic!("expected lista carrier, got {result:?}");
    };
    let mut items = items.borrow().clone();
    items.sort_by_key(|item| format!("{item:?}"));
    Ok(items)
}

#[test]
fn canonicalized_set_keys_restore_signed_character_unit_and_nested_types() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Numerus);
    let character = types.primitive(Primitive::Littera);
    let unit = types.primitive(Primitive::Vacuum);
    let tuple = types.intern(Type::Tuple(vec![integer, character, unit]));

    assert_eq!(
        copia_to_list(&mut types, integer, vec![MapKey::UInt(0), MapKey::UInt(2)])
            .expect("set<int> to lista<int>"),
        vec![Value::Int(0), Value::Int(2)],
    );
    assert_eq!(
        copia_to_list(&mut types, character, vec![MapKey::Str("λ".into())])
            .expect("set<littera> to lista<littera>"),
        vec![Value::Char('λ')],
    );
    assert_eq!(
        copia_to_list(&mut types, unit, vec![MapKey::Unit]).expect("set<vacuum> to lista<vacuum>"),
        vec![Value::Unit],
    );
    assert_eq!(
        copia_to_list(
            &mut types,
            tuple,
            vec![MapKey::Tuple(vec![
                MapKey::UInt(7),
                MapKey::Str("x".into()),
                MapKey::Unit,
            ])],
        )
        .expect("nested canonical carriers restore by tuple element type"),
        vec![Value::Tuple(vec![
            Value::Int(7),
            Value::Char('x'),
            Value::Unit,
        ])],
    );
}

#[test]
fn applied_struct_set_keys_restore_generic_field_carriers() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Numerus);
    let mut interner = Interner::new();
    let type_param = interner.intern("T");
    let field = interner.intern("value");
    let def = radix_hir::DefId(19);
    let param_ty = types.intern(Type::Param(type_param));
    let struct_base = types.intern(Type::Struct(def));
    let applied = types.intern(Type::Applied(
        struct_base,
        vec![radix_types::AppliedArg::Type(integer)],
    ));
    let source = types.intern(Type::Set(applied));
    let context = {
        let mut context = MirValidationContext::new(&types);
        context.struct_fields.insert(
            def,
            [(field, MirType::semantic(param_ty))].into_iter().collect(),
        );
        context.struct_type_params.insert(def, vec![type_param]);
        context
    };
    let program = MirProgram::new();
    let mut host = crate::host::BufferHost::default();
    let mut runner = crate::Runner::new(&program, &context, &types, &interner, &mut host);
    let key = MapKey::Struct(def, vec![(field, MapKey::UInt(11))]);
    let converted = runner
        .convert_to_array(
            Value::Set(Rc::new(RefCell::new([key].into_iter().collect()))),
            source,
            applied,
            None,
            &[],
            Span::default(),
        )
        .expect("generic set key to typed list");
    let Value::Array(items) = converted else {
        panic!("expected list carrier, got {converted:?}");
    };
    let Some(Value::Struct(actual, fields)) = items.borrow().first().cloned() else {
        panic!("expected the typed struct key");
    };
    assert_eq!(actual, def);
    assert_eq!(fields.borrow().get(&field), Some(&Value::Int(11)));
}

#[test]
fn int_to_text_map_projects_keys_for_list_int() {
    let got = tabula_to_list(
        Primitive::Numerus,
        Primitive::Textus,
        Primitive::Numerus,
        int_to_text(),
    )
    .expect("tabula<int, text> to lista<int>");
    assert_eq!(got, vec![Value::Int(5), Value::Int(9)]);
}

#[test]
fn canonicalized_character_and_unit_map_keys_restore_for_list_projection() {
    assert_eq!(
        tabula_to_list(
            Primitive::Littera,
            Primitive::Textus,
            Primitive::Littera,
            vec![(MapKey::Str("λ".into()), Value::Str("value".into()))],
        )
        .expect("tabula<littera, textus> to lista<littera>"),
        vec![Value::Char('λ')],
    );
    assert_eq!(
        tabula_to_list(
            Primitive::Vacuum,
            Primitive::Textus,
            Primitive::Vacuum,
            vec![(MapKey::Unit, Value::Str("value".into()))],
        )
        .expect("tabula<vacuum, textus> to lista<vacuum>"),
        vec![Value::Unit],
    );
}

#[test]
fn int_to_text_map_projects_values_for_list_text() {
    let got = tabula_to_list(
        Primitive::Numerus,
        Primitive::Textus,
        Primitive::Textus,
        int_to_text(),
    )
    .expect("tabula<int, text> to lista<text>");
    assert_eq!(got, vec![Value::Str("x".into()), Value::Str("y".into())]);
}

#[test]
fn text_to_int_map_projects_keys_for_list_text() {
    let got = tabula_to_list(
        Primitive::Textus,
        Primitive::Numerus,
        Primitive::Textus,
        text_to_int(),
    )
    .expect("tabula<text, int> to lista<text>");
    assert_eq!(got, vec![Value::Str("a".into()), Value::Str("b".into())]);
}

#[test]
fn text_to_int_map_projects_values_for_list_int() {
    let got = tabula_to_list(
        Primitive::Textus,
        Primitive::Numerus,
        Primitive::Numerus,
        text_to_int(),
    )
    .expect("tabula<text, int> to lista<int>");
    assert_eq!(got, vec![Value::Int(1), Value::Int(2)]);
}

#[test]
fn same_key_and_value_type_projects_keys() {
    let entries = vec![(MapKey::Str("k".into()), Value::Str("v".into()))];
    let got = tabula_to_list(
        Primitive::Textus,
        Primitive::Textus,
        Primitive::Textus,
        entries,
    )
    .expect("tabula<text, text> to lista<text>");
    assert_eq!(got, vec![Value::Str("k".into())]);
}

#[test]
fn element_matching_neither_side_fails_closed() {
    let err = tabula_to_list(
        Primitive::Numerus,
        Primitive::Textus,
        Primitive::Bivalens,
        int_to_text(),
    )
    .expect_err("lista<bool> from tabula<int, text> must not guess");
    assert_eq!(
        err.issue, "runner_valor_to_lista_conversion_failed",
        "{err:?}"
    );
}
