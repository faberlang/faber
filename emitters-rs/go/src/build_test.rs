use super::*;

#[test]
fn cached_go_runtime_reuses_stable_dir_and_builds() {
    let first = ensure_cached_go_runtime().expect("cold Go runtime cache");
    let second = ensure_cached_go_runtime().expect("warm Go runtime cache");
    assert_eq!(first, second);
    assert!(first.join("go.mod").is_file());
    if Command::new("go").arg("version").output().is_err() {
        return;
    }
    let bytes =
        build("package main\nimport \"faber/rt\"\nfunc main() { _ = rt.DisplayVerum(true) }\n")
            .expect("build minimal Go program against cached faber/rt");
    assert!(!bytes.is_empty());
}

#[test]
fn format_go_mod_replace_path_strips_windows_verbatim_prefixes() {
    assert_eq!(
        format_go_mod_replace_path(std::path::Path::new("/tmp/faber-cache/go-runtime/abc")),
        "\"/tmp/faber-cache/go-runtime/abc\""
    );
    assert_eq!(
        format_go_mod_replace_path(std::path::Path::new(r"C:\cache\go-runtime\abc")),
        "\"C:/cache/go-runtime/abc\""
    );
    assert_eq!(
        format_go_mod_replace_path(std::path::Path::new(r"\\?\C:\cache\go-runtime\abc")),
        "\"C:/cache/go-runtime/abc\""
    );
    assert_eq!(
        format_go_mod_replace_path(std::path::Path::new(
            r"\\?\UNC\server\share\cache\go-runtime\abc"
        )),
        "\"//server/share/cache/go-runtime/abc\""
    );
}
