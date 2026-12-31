use super::*;

#[test]
fn resident_reader_requires_the_same_allocation() {
    let slot = ReaderSlot::default();
    let base = radix_module::locale::latin_locale_pack();
    let fragment = LocalePack::from_library_members_str(
        r#"
[pack]
id = "la"
schema_version = 2

[[library_members]]
provider = "norma"
module_path = ["reader_test"]
kind = "function"
canonical = "read"
surface = "lege"
"#,
    )
    .expect("valid reader fragment");
    let (identity, members) = fragment
        .library_members
        .first_key_value()
        .expect("test module");
    let key = members.keys().next().expect("test member");
    let check_projection = |pack: &LocalePack| {
        assert_eq!(
            pack.library_member_surface(identity, None, key.kind, "read"),
            Some("lege")
        );
        assert_eq!(
            pack.library_member_surfaces(identity, None, key.kind, "read"),
            ["lege"]
        );
    };
    assert!(!base.library_members.contains_key(identity));
    let mut first = base.clone();
    slot.apply(&mut first, &fragment, true);
    let mut second = base.clone();
    slot.apply(&mut second, &fragment, true);
    check_projection(&first);
    assert!(std::ptr::eq(&*first, &*second));
    slot.apply(&mut first, &fragment, false);
    assert!(std::ptr::eq(&*first, &*second));
    let mut local = base.clone();
    local.diagnostics.clear();
    slot.apply(&mut local, &fragment, false);
    check_projection(&local);
    assert!(local.diagnostics.is_empty());
    assert!(!first.diagnostics.is_empty());
}
