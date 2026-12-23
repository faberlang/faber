use super::*;

#[test]
fn cached_c_runtime_reuses_headers_and_pch_across_builds() {
    let Ok(compiler) = find_compiler() else {
        return;
    };
    let first = ensure_cached_c_runtime(&compiler).expect("cold C runtime cache");
    assert!(first.include_dir.join("faber.h").is_file());
    let second = ensure_cached_c_runtime(&compiler).expect("warm C runtime cache");
    assert_eq!(first.include_dir, second.include_dir);
    assert_eq!(first.pch_header, second.pch_header);
    if let Some(pch_header) = &second.pch_header {
        assert!(
            pch_header.with_extension("h.pch").is_file()
                || pch_header.with_extension("h.gch").is_file(),
            "expected precompiled header artifact next to {}",
            pch_header.display()
        );
    }
    let built =
        compile_single_c_unit("#include \"faber.h\"\nint main(void) { return 0; }\n".to_owned())
            .expect("compile minimal faber.h program");
    assert!(!built.bytes.is_empty());
}
