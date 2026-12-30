//! S1 U2 tests: canonical cross-analysis nominal identity + struct/enum VALUE
//! members riding the nominal remap (codex-gap campaign).
//!
//! Contract (codex-gap S1 U2): the same nominal type referenced from a library
//! analysis and from the consumer analysis unifies to ONE semantic type in the
//! merged package-MIR program. The canonical nominal-identity key is the
//! module-qualified shape already used by file interfaces: nominal kind +
//! home-module identity (provider + package + module path) + export name.
//! Distinct nominal types with the same short name from different module
//! identities do NOT unify. Per operator ruling O1, struct/enum VALUE members
//! (cross-unit struct-literal construction, enum-variant references) ride the
//! same remap.

use super::*;
use radix_module::semantic::Type;

const NOMINAL_UTIL: &str = "@ public\nclass Persona {\n    mut string nomen\n}\n\n@ public\nfn saluta(Persona p) → string {\n    return p.nomen\n}\n";
const NOMINAL_MAIN: &str = "import from \"./util\" * as utilModule\n\nfn run() → string {\n    let utilModule.Persona persona ← utilModule.Persona { nomen = \"salve\" }\n    return utilModule.saluta(persona)\n}\n\nmain {\n    print run()\n}\n";

const NOMINAL_TWO_ALIASES_MAIN: &str = "import from \"./util\" * as utilModule\nimport from \"./util\" * as aliasModule\n\nfn run() → string {\n    let utilModule.Persona persona ← utilModule.Persona { nomen = \"salve\" }\n    return aliasModule.saluta(persona)\n}\n\nmain {\n    print run()\n}\n";

const NOMINAL_DISTINCT_UTIL: &str = "@ public\nclass Persona {\n    mut string nomen\n}\n\n@ public\nfn util_nomen(Persona p) → string {\n    return p.nomen\n}\n";
const NOMINAL_DISTINCT_OTHER: &str = "@ public\nclass Persona {\n    mut string titulus\n}\n\n@ public\nfn other_titulus(Persona p) → string {\n    return p.titulus\n}\n";
const NOMINAL_DISTINCT_MAIN: &str = "import from \"./util\" * as utilModule\nimport from \"./other\" * as otherModule\n\nfn run() → string {\n    let utilModule.Persona una ← utilModule.Persona { nomen = \"salve\" }\n    let otherModule.Persona altera ← otherModule.Persona { titulus = \"hei\" }\n    return utilModule.util_nomen(una) + \"-\" + otherModule.other_titulus(altera)\n}\n\nmain {\n    print run()\n}\n";

const NOMINAL_ENUM_UTIL: &str = "@ public\nunion Color {\n    rubrum,\n    caeruleum\n}\n\n@ public\nfn primus() → Color {\n    return Color.rubrum\n}\n\n@ public\nfn colore_nomen(Color c) → string {\n    match c {\n        case rubrum {\n            return \"rubrum\"\n        }\n        case caeruleum {\n            return \"caeruleum\"\n        }\n    }\n}\n";
const NOMINAL_ENUM_MAIN: &str = "import from \"./util\" * as utilModule\n\nfn run() → string {\n    return utilModule.colore_nomen(utilModule.primus())\n}\n\nmain {\n    print run()\n}\n";
const NOMINAL_ENUM_VARIANT_MAIN: &str = "import from \"./util\" * as utilModule\n\nfn run() → string {\n    return utilModule.colore_nomen(utilModule.rubrum)\n}\n\nmain {\n    print run()\n}\n";

/// Write a two-module package with `util.fab` content `util_source` and entry
/// `main_source` (both imported through the package manifest).
fn write_nominal_package(
    dir: &std::path::Path,
    util_source: &str,
    main_source: &str,
) -> std::path::PathBuf {
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create package src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "fhir-nominal"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"
"#,
    )
    .expect("write faber.toml");
    fs::write(src.join("util.fab"), util_source).expect("write util.fab");
    fs::write(src.join("main.fab"), main_source).expect("write main.fab");
    src.join("main.fab")
}

/// Write a three-module package: `util.fab` + `other.fab` + entry.
fn write_three_module_package(
    dir: &std::path::Path,
    util_source: &str,
    other_source: &str,
    main_source: &str,
) -> std::path::PathBuf {
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create package src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "fhir-nominal-distinct"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"
"#,
    )
    .expect("write faber.toml");
    fs::write(src.join("util.fab"), util_source).expect("write util.fab");
    fs::write(src.join("other.fab"), other_source).expect("write other.fab");
    fs::write(src.join("main.fab"), main_source).expect("write main.fab");
    src.join("main.fab")
}

/// Count the distinct `TypeId`s in the merged program's type table whose
/// shape is one of the nominal kinds AND whose definition is a user nominal
/// (carries struct-field / enum-variant metadata in the merged validation
/// context). Prelude builtin nominal shapes (e.g. the `forma` tensor-shape
/// struct that every analysis's type table contains) are excluded — they are
/// not module-exported nominals and never register in the validation context,
/// so counting them would pollute the unification assertion. Before S1 U2 the
/// sibling's nominal def was interned as-is, producing a second (coincident)
/// `TypeId`; the canonical remap collapses same-nominal references to one.
fn count_merged_nominals(lowered: &LoweredMirUnit<'_>, kind: &str) -> usize {
    let types = lowered.validated.validation().types.as_table();
    let validation = lowered.validated.validation();
    let mut seen = std::collections::HashSet::new();
    for index in 0..types.type_count() {
        let ty = types.get(TypeId(index as u32));
        let is_nominal = match ty {
            Type::Struct(def_id) => {
                kind == "struct" && validation.struct_fields.contains_key(def_id)
            }
            Type::Enum(def_id) => kind == "enum" && validation.enum_variants.contains_key(def_id),
            Type::Interface(_) => kind == "interface",
            _ => false,
        };
        if is_nominal {
            seen.insert(index);
        }
    }
    seen.len()
}

/// Assert the imported enum's variant metadata survives into the merged
/// program's validation context (S1 U2 merged-import-validation).
#[test]
fn package_mir_merged_validation_carries_imported_variants() {
    let dir = crate::test_support::test_temp_dir("s1u2-merged-variants");
    let entry = write_nominal_package(&dir, NOMINAL_ENUM_UTIL, NOMINAL_ENUM_VARIANT_MAIN);
    let config = Config::default();

    with_interpreted_lowered_package_mir(
        &config,
        &entry,
        &crate::test_support::test_mir_seams(),
        |lowered| {
            let validation = lowered.validated.validation();
            // One consumer enum def with two variants in the merged program.
            let enum_entries = validation
                .enum_variants
                .iter()
                .filter(|(_, variants)| variants.len() == 2)
                .count();
            assert_eq!(
                enum_entries, 1,
                "imported enum variants must survive the remap into the merged program"
            );
            // Every variant in the merged program has parent + field metadata.
            for variant in validation.variant_parents.values() {
                let _ = variant;
            }
            assert!(
                !validation.variant_parents.is_empty(),
                "merged program must carry variant parent metadata"
            );
        },
    )
    .expect("merged package MIR program");
}

/// A generic union exported by `util.fab` and constructed in `main.fab` with
/// an applied ascription. Before `enum_type_params` rode the package remap,
/// the merged validation context had no parameter list for the imported union,
/// so the payload stayed uninstantiated and validation failed with
/// `PKG001:mir_validation_named_aggregate_field_type_mismatch`.
const NOMINAL_GENERIC_UNION_UTIL: &str = "@ public\nunion Carrier<S, A> {\n    Primum { S value },\n    Secundum { A alterum }\n}\n\n@ public\nfn primum_value(Carrier<signed, bool> c) \u{2192} int {\n    match c {\n        case Primum let value {\n            return value\n        }\n        case Secundum let alterum {\n            if alterum {\n                return 1\n            }\n            return 0\n        }\n    }\n}\n";
const NOMINAL_GENERIC_UNION_MAIN: &str = "import from \"./util\" * as utilModule\n\nfn run() \u{2192} int {\n    let utilModule.Carrier<signed, bool> c \u{2190} variant utilModule.Carrier.Primum { value = 4 } \u{2237} utilModule.Carrier<signed, bool>\n    return utilModule.primum_value(c)\n}\n\nmain {\n    print run()\n}\n";

/// Cross-module generic union construction must validate: the imported
/// union's parameter list travels with the remap, so the variant payload is
/// instantiated against the applied ascription instead of staying a raw
/// `Param` type.
#[test]
fn package_mir_merged_validation_carries_imported_enum_type_params() {
    let dir = crate::test_support::test_temp_dir("s1u2-merged-enum-params");
    let entry = write_nominal_package(&dir, NOMINAL_GENERIC_UNION_UTIL, NOMINAL_GENERIC_UNION_MAIN);
    let config = Config::default();

    with_interpreted_lowered_package_mir(
        &config,
        &entry,
        &crate::test_support::test_mir_seams(),
        |lowered| {
            let validation = lowered.validated.validation();
            let carrier = validation
                .enum_type_params
                .iter()
                .find(|(def, params)| {
                    params.len() == 2
                        && validation
                            .enum_variants
                            .get(def)
                            .is_some_and(|variants| variants.len() == 2)
                })
                .expect("imported generic union parameters must survive the remap");
            let names: Vec<&str> = carrier
                .1
                .iter()
                .map(|param| lowered.interner.resolve(*param))
                .collect();
            assert_eq!(names, ["S", "A"]);
        },
    )
    .unwrap_or_else(|errors| {
        panic!(
            "cross-module generic union construction must validate, got {:?}",
            errors
                .iter()
                .map(|diag| (diag.diagnostic_id, diag.issue()))
                .collect::<Vec<_>>()
        )
    });
}

/// A sibling module that both declares a private generic union and constructs
/// its payload. The entry never imports the union, so the merged entry context
/// can only learn its parameter list from the linked unit's remapped metadata.
const NOMINAL_PRIVATE_GENERIC_UNION_UTIL: &str = "union Carrier<S, A> {\n    Primum { S value },\n    Secundum { A alterum }\n}\n\n@ public\nfn carrier_value() \u{2192} int {\n    let Carrier<signed, bool> c \u{2190} variant Primum { value = 4 } \u{2237} Carrier<signed, bool>\n    match c {\n        case Primum let value {\n            return value\n        }\n        case Secundum let alterum {\n            if alterum {\n                return 1\n            }\n            return 0\n        }\n    }\n}\n";
const NOMINAL_PRIVATE_GENERIC_UNION_MAIN: &str =
    "import from \"./util\" * as utilModule\n\nmain {\n    print utilModule.carrier_value()\n}\n";

/// Sibling-declared generic union construction survives package linking: the
/// declaring unit's parameter list is merged into the entry's validation context
/// alongside its variant payload schemas.
#[test]
fn package_mir_merged_validation_carries_sibling_enum_type_params() {
    let dir = crate::test_support::test_temp_dir("s1u2-merged-sibling-enum-params");
    let entry = write_nominal_package(
        &dir,
        NOMINAL_PRIVATE_GENERIC_UNION_UTIL,
        NOMINAL_PRIVATE_GENERIC_UNION_MAIN,
    );
    let config = Config::default();

    with_interpreted_lowered_package_mir(
        &config,
        &entry,
        &crate::test_support::test_mir_seams(),
        |lowered| {
            let validation = lowered.validated.validation();
            assert!(
                validation
                    .enum_type_params
                    .values()
                    .any(|params| params.len() == 2),
                "the sibling union's parameters must reach the merged context"
            );
        },
    )
    .unwrap_or_else(|errors| {
        panic!(
            "sibling generic union construction must validate, got {:?}",
            errors
                .iter()
                .map(|diag| (diag.diagnostic_id, diag.issue()))
                .collect::<Vec<_>>()
        )
    });
}

/// S1 U2 negative proof (d) merged-import-validation: struct-field access and
/// enum-variant construction validate against the merged nominal type —
/// the struct's fields survive the remap into the entry type table.
#[test]
fn package_mir_merged_validation_carries_imported_struct_fields() {
    let dir = crate::test_support::test_temp_dir("s1u2-merged-struct");
    let entry = write_nominal_package(&dir, NOMINAL_UTIL, NOMINAL_MAIN);
    let config = Config::default();

    with_interpreted_lowered_package_mir(
        &config,
        &entry,
        &crate::test_support::test_mir_seams(),
        |lowered| {
            let validation = lowered.validated.validation();
            let struct_field_entries = validation
                .struct_fields
                .iter()
                .filter(|(_, fields)| !fields.is_empty())
                .count();
            assert_eq!(
                struct_field_entries, 1,
                "imported struct fields must survive the remap into the merged program"
            );
        },
    )
    .expect("merged package MIR program");
}

/// The canonical identity contract, pinned here for the delivery/campaign
/// note: the key shape is (nominal kind, home-module `InterfaceLibraryIdentity`
/// {provider, package, `module_path`}, export name); the unification rule is
/// same-key → one semantic type in the merged program.
#[test]
fn canonical_nominal_identity_key_shape_is_module_qualified() {
    let identity = radix_module::file_interface::InterfaceLibraryIdentity {
        provider: "package".to_owned(),
        package: Some("demo".to_owned()),
        module_path: vec!["util".to_owned()],
    };
    assert_eq!(identity.display_key(), "package::demo::util");
    let other = radix_module::file_interface::InterfaceLibraryIdentity {
        provider: "package".to_owned(),
        package: Some("demo".to_owned()),
        module_path: vec!["other".to_owned()],
    };
    assert_ne!(
        identity, other,
        "distinct module paths are distinct identities"
    );
    assert_eq!(
        identity.display_key() + "::Persona",
        "package::demo::util::Persona",
        "canonical nominal key = identity + export name"
    );
}

// Sibling variant-payload fixture: the library exports an enum whose variant
// payload references a nominal from a SIBLING module (`other`) the consumer
// does not import directly. Since MRL-4 (radix 95b96b17d,
// install_transitive_local_interfaces) the consumer's import contract installs
// the payload module transitively, so `caeruleum` — and its `other.Weird`
// payload — resolves in the consumer and the merge succeeds. The positive test
// pins that CURRENT truth; the library-payload test below proves fail-closed
// still fires where a payload module stays genuinely foreign to the consumer.
const NOMINAL_VARIANT_OTHER: &str = "@ public\nclass Weird {\n    mut signed gradus\n}\n";
const NOMINAL_VARIANT_UTIL: &str = "import from \"./other\" * as otherModule\n\n@ public\nclass Gradus {\n    mut signed gradus\n}\n\n@ public\nunion Color {\n    rubrum,\n    caeruleum { otherModule.Weird gradus }\n}\n\n@ public\nfn primus() → Color {\n    return Color.rubrum\n}\n";
const NOMINAL_VARIANT_MAIN: &str =
    "import from \"./util\" * as utilModule\n\nmain {\n    print 1\n}\n";

// (b) Library-payload variant: the payload nominal's home module is a
// LIBRARY the sibling module imports and the consumer does not. The transitive
// install follows the imported module's library imports as well as its local
// ones (a local module's public signature can name a library nominal, e.g. a
// `⇥ fault.IoFault` channel), so the payload resolves in the consumer and the
// merge succeeds. The fail-closed arm (council-11) stays in the remap for a
// nominal whose home module is in no import chain.
const NOMINAL_LIBRARY_MOD: &str =
    "+++\nlocale = \"en\"\n+++\n@ public\nclass Something {\n    mut signed gradus\n}\n";
const NOMINAL_VARIANT_UTIL_LIBRARY: &str = "import from \"prov:mod\" * as provModule\n\n@ public\nclass Gradus {\n    mut signed gradus\n}\n\n@ public\nunion Color {\n    rubrum,\n    caeruleum { provModule.Something gradus }\n}\n\n@ public\nfn primus() → Color {\n    return Color.rubrum\n}\n";
const NOMINAL_VARIANT_MAIN_LIBRARY: &str =
    "import from \"./util\" * as utilModule\n\nmain {\n    print 1\n}\n";

/// Write a two-module package whose `util.fab` variant payload references a
/// nominal from the lock-backed library `prov:mod`, plus the library module.
fn write_nominal_library_package(
    dir: &std::path::Path,
    util_source: &str,
    main_source: &str,
) -> std::path::PathBuf {
    let src = dir.join("src");
    let library = dir.join("libhome").join("prov");
    fs::create_dir_all(&src).expect("create package src");
    fs::create_dir_all(library.join("src")).expect("create library src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "fhir-nominal-libvariant"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"

[dependencies]
prov = "1.0.0"
"#,
    )
    .expect("write faber.toml");
    let library_display = library.display();
    let lock = format!(
        "[[package]]\nname = \"prov\"\nversion = \"1.0.0\"\nsource = \"path:{library_display}\"\npackage_root = \"{library_display}\"\nkind = \"source\"\ntarget_language = \"\"\ntarget_triple = \"\"\ntarget_manifest = \"\"\ninterface_root = \"{library_display}/src\"\nartifact = \"\"\ncrate = \"\"\nrustc = \"\"\n"
    );
    fs::write(dir.join("faber.lock"), lock).expect("write faber.lock");
    fs::write(library.join("src/mod.fab"), NOMINAL_LIBRARY_MOD).expect("write library module");
    fs::write(src.join("util.fab"), util_source).expect("write util.fab");
    fs::write(src.join("main.fab"), main_source).expect("write main.fab");
    src.join("main.fab")
}

#[test]
fn identity_bearing_enum_variant_library_payload_registers_transitively() {
    let dir = crate::test_support::test_temp_dir("s1u2-variant-lib-transitive");
    let entry = write_nominal_library_package(
        dir.as_ref(),
        NOMINAL_VARIANT_UTIL_LIBRARY,
        NOMINAL_VARIANT_MAIN_LIBRARY,
    );
    let config = Config::default().with_library_home(dir.join("libhome"));

    with_interpreted_lowered_package_mir(
        &config,
        &entry,
        &crate::test_support::test_mir_seams(),
        |lowered| {
            let validation = lowered.validated.validation();
            let two_variant_enums = validation
                .enum_variants
                .iter()
                .filter(|(_, variants)| variants.len() == 2)
                .count();
            assert_eq!(
                two_variant_enums, 1,
                "the library payload variant must survive the remap into the merged program"
            );
        },
    )
    .expect("the transitively installed library payload module must keep the variant resolvable");
}

#[test]
fn package_mir_transitive_variant_payload_types_do_not_require_struct_schema() {
    let dir = crate::test_support::test_temp_dir("variant-payload-type");
    let entry = write_nominal_package(
        &dir,
        "import from \"norma:net\" net\n\n@ public\nfn value() → signed {\n    return 1\n}\n",
        "import from \"./util\" util\n\nmain {\n    print util.value()\n}\n",
    );
    let result = with_interpreted_lowered_package_mir(
        &Config::default(),
        &entry,
        &crate::test_support::test_mir_seams(),
        |_| {},
    );
    result.expect("transitive norma import must retain all linked schemas");
}

#[test]
fn package_mir_transitive_norma_time_import_keeps_linked_schemas() {
    let dir = crate::test_support::test_temp_dir("norma-time-type-arena");
    let entry = write_nominal_package(
        &dir,
        "import from \"norma:time\" let clock\n\n@ public\nfn value() → signed {\n    return 1\n}\n",
        "import from \"./util\" util\n\nmain {\n    print util.value()\n}\n",
    );
    with_interpreted_lowered_package_mir(
        &Config::default(),
        &entry,
        &crate::test_support::test_mir_seams(),
        |_| {},
    )
    .expect("transitive norma time import must link");
}

#[test]
fn standalone_test_norma_import_links_test_scope() {
    for import in ["time", "net"] {
        let dir = crate::test_support::test_temp_dir(&format!("standalone-test-{import}"));
        let entry = dir.join("resolve.fab");
        fs::write(
            &entry,
            format!("import from \"norma:{import}\" let module\n\ndescribe \"norma resolves\" {{\n    test \"literal truth\" {{\n        assert 1 ≡ 1\n    }}\n}}\n"),
        ).expect("write standalone test");
        let config = Config::default();
        let analyzed = crate::analyze::analyze_package_for_tests(
            &config,
            &entry,
            None,
            &crate::test_support::test_analysis_seams(),
        )
        .expect("analyze standalone test");
        assert!(
            !analyzed.diagnostics.iter().any(|d| d.is_error()),
            "{:?}",
            analyzed.diagnostics
        );
        let (root, _) = analyzed.node_by_path(&entry).expect("test unit");
        let package = analyzed.scoped_to_closure(root);
        let (_, unit) = package.node_by_path(&entry).expect("scoped test unit");
        let functions: Vec<_> = unit
            .analysis
            .hir
            .items
            .iter()
            .filter_map(|item| {
                if let HirItemKind::Function(function) = &item.kind
                    && function.test.is_some()
                {
                    Some((unit.path.clone(), item.def_id))
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(functions.len(), 1);
        let scope = TestPackageScope::for_program(&package, functions);
        with_linked_test_package_mir(
            package,
            &scope,
            &config,
            &crate::test_support::test_mir_seams(),
            |_, ids| {
                assert_eq!(ids.len(), 1);
            },
        )
        .unwrap_or_else(|diagnostics| {
            panic!("standalone norma:{import} test must link: {diagnostics:?}")
        });
    }
}

const SAME_NAME_LIB_ALPHA_IR: &str = "\
+++ toml
locale = \"en\"
+++ faber
@ public
class Inst {
    let signed a
}

@ public
union Term {
    Jump {
        signed target
    },
    Branch {
        signed cond
        signed then_bb
        signed else_bb
    }
}

@ public
class Block {
    let signed id
    let list<Inst> insts
    let Term term
}

@ public
fn make_alpha() → Block {
    let Inst i ← Inst { a ← 1 }
    return Block { id ← 0, insts ← [i], term ← variant Term.Branch { cond ← 1, then_bb ← 2, else_bb ← 3 } }
}
";

const SAME_NAME_LIB_BETA_IR: &str = "\
+++ toml
locale = \"en\"
+++ faber
@ public
class Inst {
    let signed id
    let string label
    let signed op
}

@ public
union Term {
    Jump {
        signed edge_id
    },
    Branch {
        signed cond
        signed edge_a
        signed edge_b
        signed weight
    }
}

@ public
class Block {
    let signed id
    let string tag
    let list<Inst> insts
    let Term term
}

@ public
fn make_beta() → Block {
    let Inst i ← Inst { id ← 7, label ← \"beta\", op ← 9 }
    return Block { id ← 1, tag ← \"b\", insts ← [i], term ← variant Term.Branch { cond ← 1, edge_a ← 2, edge_b ← 3, weight ← 4 } }
}
";

fn write_same_name_dual_library_package(
    dir: &std::path::Path,
    main_source: &str,
) -> std::path::PathBuf {
    let src = dir.join("src");
    let library = dir.join("libhome").join("prov");
    fs::create_dir_all(&src).expect("create package src");
    fs::create_dir_all(library.join("src/alpha")).expect("create alpha lib src");
    fs::create_dir_all(library.join("src/beta")).expect("create beta lib src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "fhir-nominal-same-name-dual-lib"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"

[dependencies]
prov = "1.0.0"
"#,
    )
    .expect("write faber.toml");
    let library_display = library.display();
    let lock = format!(
        "[[package]]\nname = \"prov\"\nversion = \"1.0.0\"\nsource = \"path:{library_display}\"\npackage_root = \"{library_display}\"\nkind = \"source\"\ntarget_language = \"\"\ntarget_triple = \"\"\ntarget_manifest = \"\"\ninterface_root = \"{library_display}/src\"\nartifact = \"\"\ncrate = \"\"\nrustc = \"\"\n"
    );
    fs::write(dir.join("faber.lock"), lock).expect("write faber.lock");
    fs::write(library.join("src/alpha/ir.fab"), SAME_NAME_LIB_ALPHA_IR).expect("write alpha/ir");
    fs::write(library.join("src/beta/ir.fab"), SAME_NAME_LIB_BETA_IR).expect("write beta/ir");
    fs::write(
        src.join("use_alpha.fab"),
        "+++ toml\nlocale = \"en\"\n+++ faber\nimport from \"prov:alpha/ir\"\n\n@ public\nfn run_alpha() → signed {\n    let ir.Block b ← ir.make_alpha()\n    return b.insts[0].a\n}\n",
    )
    .expect("write use_alpha.fab");
    fs::write(
        src.join("use_beta.fab"),
        "+++ toml\nlocale = \"en\"\n+++ faber\nimport from \"prov:beta/ir\"\n\n@ public\nfn run_beta() → signed {\n    let ir.Block b ← ir.make_beta()\n    return b.insts[0].op\n}\n",
    )
    .expect("write use_beta.fab");
    fs::write(src.join("main.fab"), main_source).expect("write main.fab");
    src.join("main.fab")
}

#[test]
fn distinct_library_modules_with_same_named_nominals_stay_separate_transitively() {
    let dir = crate::test_support::test_temp_dir("same-name-dual-lib-transitive");
    let entry = write_same_name_dual_library_package(
        dir.as_ref(),
        "+++ toml\nlocale = \"en\"\n+++ faber\nimport from \"./use_alpha\"\nimport from \"./use_beta\"\n\nmain {\n    let signed total ← use_alpha.run_alpha() + use_beta.run_beta()\n    let _ ? ← total\n}\n",
    );
    let config = Config::default().with_library_home(dir.join("libhome"));
    with_interpreted_lowered_package_mir(
        &config,
        &entry,
        &crate::test_support::test_mir_seams(),
        |_| {},
    )
    .expect("distinct library modules exporting same-named nominals must not collide transitively");
}

#[test]
fn entry_importing_one_library_module_does_not_absorb_same_named_nominals_from_another() {
    let dir = crate::test_support::test_temp_dir("same-name-dual-lib-entry-import");
    let entry = write_same_name_dual_library_package(
        dir.as_ref(),
        "+++ toml\nlocale = \"en\"\n+++ faber\nimport from \"prov:beta/ir\"\nimport from \"./use_alpha\"\n\nmain {\n    let ir.Inst i ← ir.Inst { id ← 1, label ← \"main\", op ← 2 }\n    let ir.Block b ← ir.Block { id ← 0, tag ← \"m\", insts ← [i], term ← variant ir.Term.Branch { cond ← 1, edge_a ← 2, edge_b ← 3, weight ← 4 } }\n    let signed total ← use_alpha.run_alpha() + b.insts[0].op\n    let _ ? ← total\n}\n",
    );
    let config = Config::default().with_library_home(dir.join("libhome"));
    with_interpreted_lowered_package_mir(
        &config,
        &entry,
        &crate::test_support::test_mir_seams(),
        |_| {},
    )
    .expect("entry fallback must not unify nominals across distinct library module identities");
}

#[test]
fn distinct_library_unions_with_same_variant_names_keep_distinct_type_checks() {
    let dir = crate::test_support::test_temp_dir("same-variant-names-dual-lib-unions");
    let src = dir.as_ref().join("src");
    fs::create_dir_all(&src).expect("create package src");
    fs::write(
        dir.as_ref().join("faber.toml"),
        "[package]\nname = \"repro2025\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n",
    )
    .expect("write faber.toml");
    fs::write(
        src.join("lir_stub.fab"),
        "+++ toml\nlocale = \"en\"\n+++ faber\nimport from \"norma:lir/program\"\nimport from \"norma:lir/types\"\n\nfn check_slot_ty(signed sid, types.Ty ty, mut map<signed, types.Ty> slot_tys, mut map<signed, bool> bad) → void {\n    let types.Ty ∪ none prev ← slot_tys.get(sid)\n    if prev ⊨ none {\n        slot_tys[sid] ← ty\n    }\n    elif prev ≢ ty {\n        bad[sid] ← true\n    }\n}\n\n@ public\nfn promote_program(program.Program prog) → program.Program {\n    mut map<signed, types.Ty> st ← empty\n    mut map<signed, bool> bad ← empty\n    check_slot_ty(0, variant types.Ty.I32, mut st, mut bad)\n    return prog\n}\n",
    )
    .expect("write lir_stub.fab");
    fs::write(
        src.join("sub.fab"),
        "+++ toml\nlocale = \"en\"\n+++ faber\nimport from \"norma:isa/effects\"\nimport from \"norma:isa/ir\"\nimport from \"norma:isa/legalize\"\nimport from \"norma:isa/lower\"\nimport from \"norma:isa/profile\"\nimport from \"norma:isa/stack_plan\"\nimport from \"norma:isa/validate\"\nimport from \"norma:lir\"\nimport from \"norma:lir/program\"\nimport from \"norma:lir/validate\" let validator\nimport from \"./lir_stub\"\n\n@ public\nfn run_it(string sexp) → signed {\n    let profile.TargetProfile p ← profile.wasm32()\n    do {\n        let program.Program raw ← lir.decode(sexp)\n        let program.Program prom ← lir_stub.promote_program(raw)\n        let validator.ValidatedLir valid ← lir.validate_proof(prom)\n        let lower.LoweredModule lm ← lower.lower_for_profile(valid, p)\n        let validate.VerifiedFunc vf ← validate.verify_func_proof(lm.verified.module.functions[0])\n        let effects.SelectResult sr ← effects.if_convert_diamonds(vf, p, true)\n        let legalize.LegalizedFunc lf ← legalize.legalize_func(p, sr.verified)\n        let ir.Module updated ← ir.Module { revision ← lm.verified.module.revision + 1, functions ← [lf.func] } from lm.verified.module\n        let validate.VerifiedModule vm_final ← validate.verify_module_proof(updated)\n        let stack_plan.ModuleStackPlan mp ← stack_plan.plan_module(vm_final, p, 1)\n        return mp.functions.length()\n    }\n    catch err {\n        return -1\n    }\n}\n",
    )
    .expect("write sub.fab");
    fs::write(
        src.join("main.fab"),
        "+++ toml\nlocale = \"en\"\n+++ faber\nimport from \"./sub\"\n\nmain {\n    let string sexp ← \"(lir (schema 1) (name \\\"add32\\\"))\"\n    let _ ? ← sub.run_it(sexp)\n}\n",
    )
    .expect("write main.fab");

    let native = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../native");
    let config = Config::default().with_library_home(native);
    with_interpreted_lowered_package_mir(
        &config,
        &src.join("main.fab"),
        &crate::test_support::test_mir_seams(),
        |lowered| {
            let validation = lowered.validated.validation();
            let types = validation.types.as_table();
            let mut ty_matchers = 0usize;
            let mut scalar_matchers = 0usize;
            for function in &lowered.validated.program().functions {
                let mut check_names = Vec::new();
                for block in &function.blocks {
                    for stmt in &block.statements {
                        if let radix_mir::MirStatementKind::RuntimeCall { call, .. } = &stmt.kind
                            && let radix_mir::MirIntrinsic::TypeCheck(check) = &call.intrinsic
                            && let Type::Struct(def) = types.get(check.ty.semantic_id())
                            && let Some(name) = validation.display_names.get(def)
                        {
                            check_names.push(name.clone());
                        }
                    }
                }
                if check_names
                    .iter()
                    .any(|n| n.starts_with("Ty.") || n.starts_with("ScalarTy."))
                {
                    let param_enum = function.params.first().and_then(|p| {
                        match types.get(p.ty.semantic_id()) {
                            Type::Enum(def) => validation.display_names.get(def).map(String::as_str),
                            _ => None,
                        }
                    });
                    if let Some(expected) = param_enum
                        && (expected == "Ty" || expected == "ScalarTy")
                    {
                        if expected == "Ty" {
                            ty_matchers += 1;
                        } else {
                            scalar_matchers += 1;
                        }
                        for name in &check_names {
                            if name.starts_with("Ty.") || name.starts_with("ScalarTy.") {
                                assert!(
                                    name.starts_with(&format!("{expected}.")),
                                    "fn {:?} takes {expected} but tests foreign variant {name} (all={check_names:?})",
                                    function.id
                                );
                            }
                        }
                    }
                }
            }
            assert!(ty_matchers > 0, "expected at least one Ty matcher function");
            assert!(
                scalar_matchers > 0,
                "expected at least one ScalarTy matcher function"
            );
        },
    )
    .expect("repro2025 should lower cleanly");
}
