use crate::scratch::Scratch;
use std::collections::BTreeSet;
use std::path::Path;

const ALL_ROLES: [Scratch; 14] = [
    Scratch::Slot,
    Scratch::Yield,
    Scratch::Request,
    Scratch::Cursor,
    Scratch::Finish,
    Scratch::Result,
    Scratch::SharedStore,
    Scratch::Value,
    Scratch::Cell,
    Scratch::Float,
    Scratch::UnionMember,
    Scratch::UnionValue,
    Scratch::SharedField,
    Scratch::TextConcat,
];

#[test]
fn every_role_has_its_own_kind_and_key() {
    let pairs: BTreeSet<(char, u32)> = ALL_ROLES.iter().map(|role| role.kind_key()).collect();
    assert_eq!(pairs.len(), ALL_ROLES.len());
}

fn collect_sources(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("source dir") {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            collect_sources(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "rs")
            && !path
                .file_name()
                .is_some_and(|name| name.to_string_lossy().ends_with("_test.rs"))
        {
            out.push(path);
        }
    }
}

/// The compiler-owned `__faber_` names are generated lifetime/region
/// parameters, structural-record metadata fields, derived item names, the
/// self carrier (`__faber_self`) and carried policy ids (`__faber_policy_`);
/// ordinary temporary locals use the shared temp allocator instead.
#[test]
fn faber_prefix_survives_only_in_item_names() {
    let mut files = Vec::new();
    collect_sources(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
        &mut files,
    );
    assert!(!files.is_empty());
    let mut found = BTreeSet::new();
    for file in files {
        let text = std::fs::read_to_string(&file).expect("read source");
        for (start, _) in text.match_indices("__faber_") {
            let tail = &text[start..];
            let end = tail
                .find(|c: char| !(c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_'))
                .unwrap_or(tail.len());
            found.insert(tail[..end].to_owned());
        }
    }
    let expected: BTreeSet<String> = [
        "__faber_ad_serve_",
        "__faber_callable",
        "__faber_cell",
        "__faber_clone",
        "__faber_compat_console_",
        "__faber_const_",
        "__faber_copy_class",
        "__faber_err",
        "__faber_gen",
        "__faber_glyph_round",
        "__faber_lazy",
        "__faber_loop_rebind_",
        "__faber_member",
        "__faber_optional_value",
        "__faber_policy_",
        "__faber_region",
        "__faber_region_",
        "__faber_self",
        "__faber_unresolved_def",
        "__faber_v",
        "__faber_view",
        "__faber_written_order",
    ]
    .iter()
    .map(|name| (*name).to_owned())
    .collect();
    assert_eq!(found, expected);
}
