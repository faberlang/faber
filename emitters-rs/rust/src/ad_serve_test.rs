use crate::ad_serve::{StaticRouteEntry, generate_static_route_table, value_convertible};
use radix_codegen_shared::CodeWriter;

#[test]
fn value_convertible_admits_scalar_value_and_list_carriers() {
    for rendered in [
        "String",
        "i64",
        "f64",
        "bool",
        "faber::Valor",
        "Vec<Vec<i64>>",
    ] {
        assert!(value_convertible(rendered), "{rendered}");
    }
    for rendered in [
        "Punctum",
        "Vec<Punctum>",
        "Option<i64>",
        "i32",
        "HashMap<String, i64>",
    ] {
        assert!(!value_convertible(rendered), "{rendered}");
    }
}

#[test]
fn static_table_lists_route_opener_flag_and_adapter_path() {
    let mut writer = CodeWriter::new();
    generate_static_route_table(
        &[StaticRouteEntry {
            route: "orders:list".into(),
            takes_opener: false,
            adapter_path: "crate::orders::__faber_ad_serve_liste".into(),
        }],
        &mut writer,
    );
    assert_eq!(
        writer.finish(),
        "static __FABER_AD_ROUTES: &[faber::StaticRoute] = &[\n    faber::StaticRoute { route: \"orders:list\", takes_opener: false, start: crate::orders::__faber_ad_serve_liste },\n];\n"
    );
}
