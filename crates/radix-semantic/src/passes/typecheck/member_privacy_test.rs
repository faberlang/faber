//! Genus member privacy: module-scoped `@ privata`, package-scoped `@ interna`,
//! and construction-literal / `from` visibility enforcement.
//!
//! Members are public by default. `@ privata` is module-scoped: accessible to
//! the class's own methods, same-file functions, `incipit`, and co-located
//! `+++ faber test` sections, and hidden outside the defining module. `@ interna`
//! is package-scoped: accessible within the defining package and hidden outside
//! it. A construction literal `Genus { ... }` and update `Genus { ... } ex src`
//! (as well as structural `record ↦ Genus` conversions) are legal only where
//! every instance field of `Genus` is visible. A write through a union overlap
//! requires the same declared visibility on every member.
//!
//! Fixtures use Latin spellings: test helpers require an explicit locale pack, so these
//! fixtures ride the workspace Latin pack through the `_la` helpers.

use std::collections::BTreeMap;

use radix_diagnostics::{DiagnosticArg, DiagnosticId};

use crate::test_support;

const ARCA: &str = "\
genus Arca {
    @ privata
    varia signatus secretum
    varia signatus apertum

    functio lege() → signatus {
        redde ego.secretum
    }

    functio muta(signatus n) → vacuum {
        ego.secretum ← n
        ego.occulta()
    }

    functio compara(Arca alia) → bivalens {
        redde ego.secretum ≡ alia.secretum
    }

    @ privata
    functio occulta() → vacuum {
    }
}

";

fn arca(body: &str) -> String {
    format!("{ARCA}incipit {{\n    varia Arca a ← Arca {{ secretum = 1, apertum = 2 }}\n{body}\n}}")
}

#[test]
fn own_methods_reach_private_members_and_construction_sets_them() {
    test_support::assert_accepts_la(&arca(
        "    nota a.lege()\n    a.muta(3)\n    nota a.compara(a)",
    ));
}

#[test]
fn unmarked_members_are_public() {
    test_support::assert_accepts_la(&arca("    a.apertum ← 5\n    nota a.apertum"));
}

#[test]
fn same_file_code_reaches_private_members_and_updates_via_from() {
    test_support::assert_accepts_la(&arca(
        "    nota a.secretum\n    a.secretum ← 4\n    a.occulta()\n    sit Arca b ← Arca { apertum = 7 } ex a\n    nota b.secretum",
    ));
}

#[test]
fn same_file_free_constructor_and_inspector_reach_private_members() {
    test_support::assert_accepts_la(&format!(
        "{ARCA}functio fac(signatus n) → Arca {{\n    redde Arca {{ secretum = n, apertum = 0 }}\n}}\n\nfunctio inspice(Arca a) → signatus {{\n    a.occulta()\n    redde a.secretum\n}}\n"
    ));
}

fn function(circulus: &str, quadratum: &str) -> String {
    format!(
        "genus Circulus {{\n    {circulus}varia textus nomen\n}}\n\n\
         genus Quadratum {{\n    {quadratum}varia textus nomen\n}}\n\n\
         functio f(Circulus ∪ Quadratum x) {{\n    varia Circulus ∪ Quadratum y ← copy x\n    y.nomen ← \"z\"\n}}"
    )
}

#[test]
fn union_write_with_differing_member_visibility_is_rejected() {
    test_support::assert_rejects_with_id_and_args_la(
        &function("@ interna\n    ", ""),
        radix_diagnostics::DiagnosticId::UnionMemberVisibilityDiffers,
        &[
            DiagnosticArg::new("member", "nomen"),
            DiagnosticArg::new(
                "detail",
                "`@ interna` in Circulus, `@ publica` in Quadratum",
            ),
        ],
    );
}

#[test]
fn union_write_with_matching_member_visibility_is_accepted() {
    test_support::assert_accepts_la(&function("@ interna\n    ", "@ interna\n    "));
}

// IMPORTED TYPES

fn imported_interface() -> crate::file_interface::FileInterface {
    use crate::Primitive;
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceCallable, InterfaceMethodExport,
        InterfaceNominalKind, InterfaceNominalType, InterfaceStructExport, InterfaceStructField,
        InterfaceTypeSnapshot,
    };
    use radix_syntax::{FieldModifier, MemberVisibility};

    let field = |name: &str, visibility| InterfaceStructField {
        name: name.to_owned(),
        ty: InterfaceTypeSnapshot::Primitive(Primitive::Int),
        optional: false,
        required: true,
        default: None,
        modifier: Some(FieldModifier::Mut),
        visibility,
    };
    let const_field = |name: &str, visibility| InterfaceStructField {
        name: name.to_owned(),
        ty: InterfaceTypeSnapshot::Primitive(Primitive::Int),
        optional: false,
        required: false,
        default: None,
        modifier: Some(FieldModifier::Const),
        visibility,
    };
    let method = |name: &str, visibility| InterfaceMethodExport {
        name: name.to_owned(),
        callable: InterfaceCallable {
            mutates_receiver: Some(false),
            type_params: Vec::new(),
            params: Vec::new(),
            ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Void)),
            err: None,
            is_async: false,
            is_generator: false,
            tensor_edge_policy_requirements: Vec::new(),
            eligibility: None,
            device: None,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        },
        visibility,
        unavailable: Vec::new(),
    };
    let ctor = |struct_name: &str| InterfaceCallable {
        mutates_receiver: Some(false),
        type_params: Vec::new(),
        params: Vec::new(),
        ret: Box::new(InterfaceTypeSnapshot::Nominal(InterfaceNominalType {
            name: struct_name.to_owned(),
            kind: InterfaceNominalKind::Struct,
            identity: None,
            kind_guessed: false,
        })),
        err: None,
        is_async: false,
        is_generator: false,
        tensor_edge_policy_requirements: Vec::new(),
        eligibility: None,
        device: None,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };

    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "Arca".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            params: Vec::new(),
            name: "Arca".to_owned(),
            fields: vec![
                field("secretum", MemberVisibility::Private),
                field("domesticum", MemberVisibility::Internal),
                field("apertum", MemberVisibility::Public),
            ],
            methods: vec![
                method("occulta", MemberVisibility::Private),
                method("domestica", MemberVisibility::Internal),
            ],
            annotation_contract: None,
        }),
    });
    interface.insert(FileExport {
        name: "fac_arcam".to_owned(),
        kind: FileExportKind::Function(ctor("Arca")),
    });
    interface.insert(FileExport {
        name: "Domestica".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            params: Vec::new(),
            name: "Domestica".to_owned(),
            fields: vec![
                field("domesticum", MemberVisibility::Internal),
                field("apertum", MemberVisibility::Public),
            ],
            methods: vec![method("domestica", MemberVisibility::Internal)],
            annotation_contract: None,
        }),
    });
    interface.insert(FileExport {
        name: "fac_domesticam".to_owned(),
        kind: FileExportKind::Function(ctor("Domestica")),
    });
    interface.insert(FileExport {
        name: "Aperta".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            params: Vec::new(),
            name: "Aperta".to_owned(),
            fields: vec![
                const_field("CLAVIS", MemberVisibility::Private),
                field("apertum", MemberVisibility::Public),
            ],
            methods: Vec::new(),
            annotation_contract: None,
        }),
    });
    interface
}

fn importer_config(same_package: bool, self_test_import: Option<&str>) -> crate::PassConfig {
    use crate::passes::visibility_annotation::VisibilityTier;
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    let exports = BTreeMap::from([
        ("Arca".to_owned(), VisibilityTier::Public),
        ("fac_arcam".to_owned(), VisibilityTier::Public),
        ("Domestica".to_owned(), VisibilityTier::Public),
        ("fac_domesticam".to_owned(), VisibilityTier::Public),
        ("Aperta".to_owned(), VisibilityTier::Public),
    ]);
    let key = self_test_import.unwrap_or("arcae").to_owned();
    config.namespace_exports = BTreeMap::from([(key.clone(), exports)]);
    config.file_interfaces = BTreeMap::from([(key.clone(), imported_interface())]);
    config.namespace_seams = BTreeMap::from([(key, same_package)]);
    config.self_test_import = self_test_import.map(str::to_owned);
    config
}

fn analyze_importer(body: &str, same_package: bool) -> test_support::AnalyzedFixture {
    test_support::analyze_source_with_config_la(
        &format!("importa ex \"./arcae\" arcae\n\nincipit {{\n{body}\n}}"),
        importer_config(same_package, None),
    )
}

fn has_error_id_with_args(
    result: &test_support::AnalyzedFixture,
    expected: DiagnosticId,
    member: &str,
    owner: &str,
) -> bool {
    result.diagnostics.iter().any(|err| {
        err.is_error()
            && test_support::has_id(err, expected)
            && err
                .args
                .iter()
                .any(|arg| arg.name == "member" && arg.value == member)
            && err
                .args
                .iter()
                .any(|arg| arg.name == "owner" && arg.value == owner)
    })
}

#[test]
fn imported_private_members_and_construction_are_rejected_even_in_same_package() {
    let read = analyze_importer(
        "    varia arcae.Arca a ← arcae.fac_arcam()\n    nota a.secretum",
        true,
    );
    assert!(
        has_error_id_with_args(&read, DiagnosticId::MemberPrivateRead, "secretum", "Arca"),
        "{:?}",
        read.diagnostics
    );

    let write = analyze_importer(
        "    varia arcae.Arca a ← arcae.fac_arcam()\n    a.secretum ← 4",
        true,
    );
    assert!(
        has_error_id_with_args(&write, DiagnosticId::MemberPrivateWrite, "secretum", "Arca"),
        "{:?}",
        write.diagnostics
    );

    let call = analyze_importer(
        "    varia arcae.Arca a ← arcae.fac_arcam()\n    a.occulta()",
        true,
    );
    assert!(
        has_error_id_with_args(&call, DiagnosticId::MemberPrivateCall, "occulta", "Arca"),
        "{:?}",
        call.diagnostics
    );

    let construct = analyze_importer(
        "    sit arcae.Arca a ← arcae.Arca { secretum = 1, domesticum = 2, apertum = 3 }",
        true,
    );
    assert!(
        has_error_id_with_args(
            &construct,
            DiagnosticId::MemberPrivateConstruct,
            "secretum",
            "Arca"
        ),
        "{:?}",
        construct.diagnostics
    );

    let from_update = analyze_importer(
        "    sit arcae.Arca a ← arcae.fac_arcam()\n    sit arcae.Arca b ← arcae.Arca { apertum = 9 } ex a",
        true,
    );
    assert!(
        has_error_id_with_args(
            &from_update,
            DiagnosticId::MemberPrivateConstruct,
            "secretum",
            "Arca"
        ),
        "{:?}",
        from_update.diagnostics
    );

    let from_empty = analyze_importer(
        "    sit arcae.Arca a ← arcae.fac_arcam()\n    sit arcae.Arca b ← arcae.Arca { } ex a",
        true,
    );
    assert!(
        has_error_id_with_args(
            &from_empty,
            DiagnosticId::MemberPrivateConstruct,
            "secretum",
            "Arca"
        ),
        "{:?}",
        from_empty.diagnostics
    );
}

#[test]
fn imported_private_field_in_record_conversion_is_rejected() {
    let to_genus = analyze_importer(
        "    sit ratio<secretum: signatus, domesticum: signatus, apertum: signatus> r ← { secretum = 1, domesticum = 2, apertum = 3 }\n    sit arcae.Arca a ← r ↦ arcae.Arca",
        true,
    );
    assert!(
        has_error_id_with_args(
            &to_genus,
            DiagnosticId::MemberPrivateConstruct,
            "secretum",
            "Arca"
        ),
        "{:?}",
        to_genus.diagnostics
    );

    let to_record = analyze_importer(
        "    sit arcae.Arca a ← arcae.fac_arcam()\n    sit ratio<secretum: signatus, domesticum: signatus, apertum: signatus> r ← a ↦ ratio<secretum: signatus, domesticum: signatus, apertum: signatus>",
        true,
    );
    assert!(
        has_error_id_with_args(
            &to_record,
            DiagnosticId::MemberPrivateRead,
            "secretum",
            "Arca"
        ),
        "{:?}",
        to_record.diagnostics
    );
}

#[test]
fn imported_internal_members_and_construction_are_reachable_in_the_same_package() {
    let result = analyze_importer(
        "    varia arcae.Domestica d ← arcae.Domestica { domesticum = 2, apertum = 3 }\n    d.domesticum ← 4\n    nota d.domesticum\n    d.domestica()\n    sit arcae.Domestica e ← arcae.Domestica { apertum = 5 } ex d\n    nota e.domesticum",
        true,
    );
    assert!(result.is_ok(), "{:?}", result.diagnostics);
}

#[test]
fn imported_internal_members_and_construction_are_rejected_across_packages() {
    let read = analyze_importer(
        "    varia arcae.Domestica d ← arcae.fac_domesticam()\n    nota d.domesticum",
        false,
    );
    assert!(
        has_error_id_with_args(
            &read,
            DiagnosticId::MemberInternalRead,
            "domesticum",
            "Domestica"
        ),
        "{:?}",
        read.diagnostics
    );

    let write = analyze_importer(
        "    varia arcae.Domestica d ← arcae.fac_domesticam()\n    d.domesticum ← 4",
        false,
    );
    assert!(
        has_error_id_with_args(
            &write,
            DiagnosticId::MemberInternalWrite,
            "domesticum",
            "Domestica"
        ),
        "{:?}",
        write.diagnostics
    );

    let call = analyze_importer(
        "    varia arcae.Domestica d ← arcae.fac_domesticam()\n    d.domestica()",
        false,
    );
    assert!(
        has_error_id_with_args(
            &call,
            DiagnosticId::MemberInternalCall,
            "domestica",
            "Domestica"
        ),
        "{:?}",
        call.diagnostics
    );

    let construct = analyze_importer(
        "    sit arcae.Domestica d ← arcae.Domestica { domesticum = 2, apertum = 3 }",
        false,
    );
    assert!(
        has_error_id_with_args(
            &construct,
            DiagnosticId::MemberInternalConstruct,
            "domesticum",
            "Domestica"
        ),
        "{:?}",
        construct.diagnostics
    );

    let from_update = analyze_importer(
        "    sit arcae.Domestica d ← arcae.fac_domesticam()\n    sit arcae.Domestica e ← arcae.Domestica { apertum = 9 } ex d",
        false,
    );
    assert!(
        has_error_id_with_args(
            &from_update,
            DiagnosticId::MemberInternalConstruct,
            "domesticum",
            "Domestica"
        ),
        "{:?}",
        from_update.diagnostics
    );
}

#[test]
fn private_const_member_does_not_block_external_construction() {
    let construct = analyze_importer(
        "    sit arcae.Aperta a ← arcae.Aperta { apertum = 1 }\n    nota a.apertum",
        false,
    );
    assert!(construct.is_ok(), "{:?}", construct.diagnostics);

    let const_read = analyze_importer("    nota arcae.Aperta.CLAVIS", true);
    assert!(
        has_error_id_with_args(
            &const_read,
            DiagnosticId::MemberPrivateRead,
            "CLAVIS",
            "Aperta"
        ),
        "{:?}",
        const_read.diagnostics
    );
}

#[test]
fn colocated_test_section_self_import_reaches_private_members_and_constructs() {
    let result = test_support::analyze_source_with_config_la(
        "importa ex \"./arcae\" fixum Arca\n\nproba \"same module\" {\n    varia Arca a ← Arca { secretum = 1, domesticum = 2, apertum = 3 }\n    a.secretum ← 4\n    adfirma a.secretum ≡ 4\n    a.occulta()\n    sit Arca b ← Arca { apertum = 9 } ex a\n    adfirma b.secretum ≡ 4\n}\n",
        importer_config(true, Some("./arcae")),
    );
    assert!(result.is_ok(), "{:?}", result.diagnostics);
}
