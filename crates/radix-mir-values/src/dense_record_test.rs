//! Dense record-row refusals name the nested aggregate they cannot encode: a
//! nested structural-record field refuses `Record`, a nested genus field keeps
//! `NestedGenus`.

use super::*;
use radix_lexer::Interner;
use radix_mir_core::MirInterner;
use radix_types::NumericWidth;

const DEF: DefId = DefId(11);
const NESTED: DefId = DefId(12);

/// A context carrying `interner`, as the record resolver's nested-genus and
/// structural-record arms require.
fn context<'a>(table: &'a TypeTable, interner: &'a Interner) -> MirValidationContext<'a> {
    let mut ctx = MirValidationContext::new(table);
    ctx.interner = MirInterner::Borrowed(interner);
    ctx
}

/// Declare `def`'s fields in declaration order; the resolver reads them from
/// the side tables, and a genus without them refuses `UnknownFields`.
fn declare(ctx: &mut MirValidationContext<'_>, def: DefId, fields: &[(Symbol, TypeId)]) {
    ctx.struct_fields.insert(
        def,
        fields
            .iter()
            .map(|(name, ty)| (*name, MirType::semantic(*ty)))
            .collect(),
    );
    ctx.struct_field_order
        .insert(def, fields.iter().map(|(name, _)| *name).collect());
}

#[test]
fn nested_record_and_genus_fields_refuse_by_their_own_names() {
    let mut interner = Interner::new();
    let mut table = TypeTable::new();
    let f32 = table.sized_numeric(Primitive::Float, NumericWidth::F32);
    // A structural record: the resolver lays it out as one Record-element
    // field, and the dense codec refuses that field by name.
    let record = table.record([(interner.intern("x"), f32)]);
    // A nested genus resolves from its own facts into one Record-element
    // field; dense's own Record arm keeps the genus name for that element.
    let nested_genus = table.intern(Type::Struct(NESTED));
    let genus = table.intern(Type::Struct(DEF));
    let (rec, nest, leaf) = (
        interner.intern("rec"),
        interner.intern("nest"),
        interner.intern("y"),
    );

    let mut ctx = context(&table, &interner);
    declare(&mut ctx, DEF, &[(rec, record)]);
    assert_eq!(
        RecordLayout::resolve(genus, &ctx).expect_err("a nested record must be refused"),
        StructLayoutRefusal::Record
    );

    let mut ctx = context(&table, &interner);
    declare(&mut ctx, DEF, &[(nest, nested_genus)]);
    declare(&mut ctx, NESTED, &[(leaf, f32)]);
    assert_eq!(
        RecordLayout::resolve(genus, &ctx).expect_err("a nested genus must be refused"),
        StructLayoutRefusal::NestedClass
    );
}

/// A nested genus is refused before the codec can name it when its own field
/// facts are missing: the resolver's fact check, not the dense naming arm, is
/// what answers.
#[test]
fn nested_genus_without_field_facts_refuses_unknown_fields() {
    let mut interner = Interner::new();
    let mut table = TypeTable::new();
    let nested_genus = table.intern(Type::Struct(NESTED));
    let genus = table.intern(Type::Struct(DEF));
    let nest = interner.intern("nest");
    let mut ctx = context(&table, &interner);
    declare(&mut ctx, DEF, &[(nest, nested_genus)]);
    assert_eq!(
        RecordLayout::resolve(genus, &ctx).expect_err("a nested genus must be refused"),
        StructLayoutRefusal::UnknownFields
    );
}

#[test]
fn d64_record_layout_resolves_decodes_and_encodes() {
    let mut interner = Interner::new();
    let mut table = TypeTable::new();
    let d64 = table.sized_numeric(Primitive::Int, NumericWidth::D64);
    let genus = table.intern(Type::Struct(DEF));
    let price = interner.intern("price");
    let mut ctx = MirValidationContext::new(&table);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.struct_fields
        .insert(DEF, FxHashMap::from_iter([(price, MirType::semantic(d64))]));
    ctx.struct_field_order.insert(DEF, vec![price]);

    let layout = Arc::new(RecordLayout::resolve(genus, &ctx).expect("d64 record layout resolves"));
    assert_eq!(layout.size(), 8);

    let initial: i64 = -123_456_789;
    let mut storage = DenseStorage::from_record_bytes(layout, initial.to_le_bytes().to_vec())
        .expect("single d64 row builds");
    let Some(Value::Struct(def, fields)) = storage.get(0) else {
        panic!("expected decoded struct row");
    };
    assert_eq!(def, DEF);
    assert_eq!(fields.borrow().get(&price), Some(&Value::Int(initial)));

    let updated = Value::Struct(
        DEF,
        Rc::new(RefCell::new(FxHashMap::from_iter([(
            price,
            Value::Dec(1_234_567_895, 9),
        )]))),
    );
    assert!(storage.set(0, &updated));
    let Some(Value::Struct(_, fields)) = storage.get(0) else {
        panic!("expected updated struct row");
    };
    // 123456789.5e-9 rounds half-even to 123456790e-8.
    assert_eq!(fields.borrow().get(&price), Some(&Value::Int(123_456_790)));

    let wrong_carrier = Value::Struct(
        DEF,
        Rc::new(RefCell::new(FxHashMap::from_iter([(
            price,
            Value::UInt(1),
        )]))),
    );
    assert!(!storage.set(0, &wrong_carrier));
}
