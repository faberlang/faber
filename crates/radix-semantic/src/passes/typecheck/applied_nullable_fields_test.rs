//! Nullable carriers for unread optional generic fields are part of the completed
//! semantic type table, including applied declarations imported through a file contract.

use std::collections::BTreeMap;

use crate::file_interface::{
    FileExport, FileExportKind, FileInterface, InterfaceGenericParam, InterfaceStructExport,
    InterfaceStructField, InterfaceTypeSnapshot,
};
use crate::passes::visibility_annotation::VisibilityTier;
use crate::{Primitive, Type};

fn assert_concrete_optional_is_interned(unit: &crate::test_support::AnalyzedFixture) {
    assert!(unit.is_ok(), "diagnostics: {:?}", unit.diagnostics);
    let concrete = unit.types.primitive(Primitive::Numerus);
    assert!(
        (0..unit.types.type_count()).any(|index| {
            let ty = crate::TypeId(u32::try_from(index).expect("type table fits TypeId"));
            matches!(unit.types.get(ty), Type::Option(inner) if unit.types.equals(*inner, concrete))
        }),
        "the applied field's Option<numerus> carrier must be interned"
    );
}

#[test]
fn local_applied_struct_interns_carrier_for_unread_optional_field() {
    let unit = crate::test_support::analyze_source_la(
        r#"genus Box<T> {
    varia T value sponte
}

incipit {
    sit Box<numerus> box ← Box {}
    nota 1
}"#,
    );
    assert_concrete_optional_is_interned(&unit);
}

#[test]
fn inferred_applied_struct_interns_carrier_for_unread_optional_field() {
    let unit = crate::test_support::analyze_source_la(
        r#"genus Box<T> {
    varia T value sponte
}

incipit {
    sit _ box ← Box { value = 41 }
    nota 1
}"#,
    );
    assert_concrete_optional_is_interned(&unit);
}

fn imported_box_interface() -> FileInterface {
    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "Box".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            name: "Box".to_owned(),
            params: vec![InterfaceGenericParam {
                name: "T".to_owned(),
                kind: radix_syntax::GenericParamKind::Typus,
            }],
            fields: vec![InterfaceStructField {
                name: "value".to_owned(),
                ty: InterfaceTypeSnapshot::Param("T".to_owned()),
                optional: true,
                required: false,
                default: None,
                modifier: Some(radix_syntax::FieldModifier::Varia),
                visibility: radix_syntax::MemberVisibility::Publica,
            }],
            methods: Vec::new(),
            annotation_contract: None,
        }),
    });
    interface
}

#[test]
fn imported_applied_struct_interns_carrier_for_unread_optional_field() {
    let unit = crate::test_support::analyze_source_with_import_contract_la(
        r#"importa ex "./box" lib

incipit {
    sit lib.Box<numerus> box ← lib.Box {}
    nota 1
}"#,
        BTreeMap::from([(
            "lib".to_owned(),
            BTreeMap::from([("Box".to_owned(), VisibilityTier::Publica)]),
        )]),
        BTreeMap::from([("lib".to_owned(), imported_box_interface())]),
    );
    assert_concrete_optional_is_interned(&unit);
}
