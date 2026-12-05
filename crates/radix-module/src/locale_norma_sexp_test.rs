use super::load_library_locale_pack;
use crate::file_interface::{InterfaceLibraryIdentity, InterfaceMemberKind};
use std::path::PathBuf;

#[test]
fn norma_sexp_resolves_both_provider_identities() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../lib/norma");
    let identities = [
        InterfaceLibraryIdentity { provider: "norma".into(), package: None, module_path: vec!["sexp".into()] },
        InterfaceLibraryIdentity {
            provider: "package".into(),
            package: Some("norma".into()),
            module_path: vec!["sexp".into()],
        },
    ];
    for (locale, parse, print) in [("en", "parse", "print"), ("la", "solve", "scribe")] {
        let pack = load_library_locale_pack(&root, locale).unwrap().unwrap();
        for identity in &identities {
            for (canonical, surface) in [("parse", parse), ("print", print)] {
                assert_eq!(
                    pack.library_member_surface(identity, None, InterfaceMemberKind::Function, canonical),
                    Some(surface)
                );
                assert_eq!(
                    pack.library_member_canonical(identity, None, InterfaceMemberKind::Function, surface),
                    Some(canonical)
                );
            }
        }
    }
}
