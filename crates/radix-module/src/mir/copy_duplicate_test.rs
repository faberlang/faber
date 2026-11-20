//! `copy` marker semantics on the MIR path (mutability-engine D-6; operator
//! ruling 2026-09-24): a `copy` bind or parameter is a deep duplicate at
//! acquisition and the source stays live. Unmarked binds alias (D-1).


const COPY_PARAM: &str = r#"+++
locale = "en"
+++
fn take(copy list<int> xs) → int {
    mut list<int> fresh ← xs
    fresh.append(5)
    return fresh.length()
}
main {
    let list<int> a ← [1, 2]
    print take(copy a)
    print a.length()
}
"#;

const GENUS_BIND_ALIAS: &str = r#"+++
locale = "en"
+++
class V3 {
    mut f64 x = 0.0
}
main {
    mut V3 a ← V3 { x = 1.0 }
    mut V3 b ← a
    b.x ← 5.0
    print a.x
}
"#;

#[cfg(feature = "mir-llvm")]
fn llvm_text(name: &str, source: &str) -> String {
    let result = crate::program::compile_cli_source(name, source, crate::codegen::Target::MirLlvm);
    for diagnostic in &result.diagnostics {
        assert!(!diagnostic.is_error(), "fixture {name} failed: {diagnostic:?}");
    }
    match result.output {
        Some(crate::Output::LlvmText(out)) => out.code,
        _ => panic!("no LLVM text for {name}: {:?}", result.diagnostics),
    }
}

/// LLVM genus locals are inline aggregates; the alias bind must address the
/// source slot instead of copying the aggregate into a fresh alloca.
#[cfg(feature = "mir-llvm")]
#[test]
fn llvm_class_bind_addresses_source_slot() {
    let code = llvm_text("genus-alias.fab", GENUS_BIND_ALIAS);
    let main = code
        .find("define")
        .map_or(code.as_str(), |start| &code[start..]);
    assert!(
        main.contains("%l1.addr = getelementptr inbounds { double }, ptr %l0.addr, i32 0"),
        "alias bind must address the source slot:\n{main}"
    );
    assert!(!main.contains("%l1.addr = alloca"), "an alias bind owns no storage:\n{main}");
}

#[cfg(feature = "mir-llvm")]
#[test]
fn llvm_copy_param_clones_the_list() {
    let code = llvm_text("copy-param.fab", COPY_PARAM);
    assert!(
        code.contains("@__faber_rt_v1_array_clone("),
        "copy parameter entry must clone the lista:\n{code}"
    );
}
