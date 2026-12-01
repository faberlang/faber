use super::*;

#[test]
fn type_table_seeds_primitives() {
    let table = TypeTable::new();
    for prim in [
        Primitive::String,
        Primitive::Int,
        Primitive::Float,
        Primitive::Bool,
        Primitive::None,
        Primitive::Void,
        Primitive::Never,
        Primitive::Unknown,
        Primitive::Bytes,
        Primitive::Regex,
        Primitive::Match,
        Primitive::Json,
        Primitive::Value,
        Primitive::Ascii,
        Primitive::Char,
        Primitive::Instant,
        Primitive::Signed,
        Primitive::Unsigned,
    ] {
        let id = table.primitive(prim);
        assert!(
            matches!(table.get(id), Type::Primitive(p) if *p == prim),
            "expected {prim:?} to be seeded, got {id:?}"
        );
    }
}
