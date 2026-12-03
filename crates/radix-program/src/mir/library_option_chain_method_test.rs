//! Library-home option-chain method lane: a linked library unit's
//! `found?.method()` on a sibling-imported nominal must lower as an
//! option-chain call link, not a value callee.
//!
//! A library unit's cached analysis carries no `PackageImportIdentities`
//! (package analysis stamps package units only), so the linked method targets
//! the merger computed for the unit were dropped before lowering. The
//! `?.method()` branch in `lower_call` then missed, the option-wrapped callee
//! lowered as `MirCallee::Value` on a field-chain temp, and validation refused
//! the program with "value callee is not callable" — only when linked from
//! outside the library's own package, where the same source is a package unit
//! and links fine. `rewrite_analysis_namespace_calls` now installs a default
//! identity record carrying the unit's linked method targets; the record's
//! empty imports/module_segments keep every other consumer inert.
//!
//! The closure passed to `list.find` captures the method's `name` parameter on
//! purpose: the closure-environment machinery is already proven by
//! `closure_env_link_test.rs`, and the repro needs a capturing closure inside
//! the library method to rule the closure out as the trigger.

use super::*;
use radix_mir_interpreter::BufferHost;

const ATTRIBUTE_LIB: &str = r#"+++
locale = "en"
+++

@ public
class Attribute {
    mut string name
    mut int count

    fn scalar_count() → int {
        return self.count
    }
}
"#;

const DATA_LIB: &str = r#"+++
locale = "en"
+++

import from "geolib:attribute" attribute

@ public
class Geometry {
    mut list<attribute.Attribute> attributes

    fn attribute_scalar_count(string name) → int ∪ none {
        let attribute.Attribute ∪ none found ← self.attributes.find(
            (attribute.Attribute attr) → bool ∴ attr.name ≡ name
        )
        return found?.scalar_count()
    }
}

@ public
fn sample() → Geometry {
    return Geometry {
        attributes = [
            attribute.Attribute { name = "width", count = 3 },
            attribute.Attribute { name = "height", count = 7 }
        ]
    }
}
"#;

const MAIN: &str = r#"+++
locale = "en"
+++

import from "geolib:data" data

main {
    let data.Geometry g ← data.sample()
    print g.attribute_scalar_count("width")
    print g.attribute_scalar_count("missing")
}
"#;

fn write_library_home(dir: &std::path::Path) {
    let library = dir.join("libhome").join("geolib");
    let src = library.join("src");
    fs::create_dir_all(&src).expect("create geolib src");
    fs::write(
        library.join("faber.toml"),
        r#"
[package]
name = "geolib"
version = "1.0.0"
edition = "balbus"

[library]
provider = "geolib"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["clif"]

[locale]
locale = "en"
"#,
    )
    .expect("write geolib faber.toml");
    fs::write(src.join("attribute.fab"), ATTRIBUTE_LIB).expect("write attribute.fab");
    fs::write(src.join("data.fab"), DATA_LIB).expect("write data.fab");
}

fn write_entry_package(dir: &std::path::Path) -> std::path::PathBuf {
    // No [dependencies] and no lockfile: the import resolves through the
    // library home, the same route as `faber run --library-home <dir> <file>`.
    let package_root = dir.join("pkg");
    let src = package_root.join("src");
    fs::create_dir_all(&src).expect("create entry package src");
    fs::write(
        package_root.join("faber.toml"),
        r#"
[package]
name = "library-option-chain"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"

[locale]
locale = "en"
"#,
    )
    .expect("write entry faber.toml");
    fs::write(src.join("main.fab"), MAIN).expect("write main.fab");
    src.join("main.fab")
}

#[test]
fn package_mir_library_option_chain_method_links_from_library_home() {
    let dir = crate::test_support::test_temp_dir("library-option-chain-method");
    write_library_home(dir.as_ref());
    let entry = write_entry_package(dir.as_ref());
    let config = Config::default().with_library_home(dir.join("libhome"));

    let mut host = BufferHost::default();
    run_package_mir(&config, &entry, &crate::test_support::test_mir_seams(), &mut host)
        .unwrap_or_else(|diagnostics| {
            panic!(
                "a library method calling an option-chain method on a sibling-imported nominal must link and run: {diagnostics:?}"
            )
        });
    assert_eq!(
        host.stdout_lines,
        vec!["3".to_owned(), "none".to_owned()],
        "the hit prints 3 and the miss prints none"
    );
}
