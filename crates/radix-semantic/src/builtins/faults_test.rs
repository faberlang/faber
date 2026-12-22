//! The built-in fault unions resolve through the implicit prelude.
//!
//! The canonical shape is the embedded `runtime/faults.fab`; registration
//! follows the `trapped` precedent and injection is per named family. These
//! tests pin the read-back shape, the registry sync with `FAULT_CODES`, the
//! user-id budget, and the injection gate. Variant construction, matching,
//! and payload binding behavior live with the corpus (`fault-prelude`).
//!
//! Fixtures use latin spellings (`functio`, `redde`, `finge`, `sit`, `nota`)
//! because the radix unit-test harness compiles bare source without the
//! en-locale lex pack.

use crate::builtins::faults::{FaultFamilyKind, family_type};
use crate::test_support::analyze_source_la;
use radix_hir::{HirEnum, HirItem, HirItemKind, HirModule};
use radix_runtime_contract::fault_codes::{FAULT_CODES, fault_code};

/// The whole embedded source reads back with the ruled shape.
#[test]
fn embedded_source_reads_the_five_families() {
    let families = crate::builtins::faults::read_families();
    let expected: [&[&str]; 5] = [
        &["Failed", "OutOfRange"],
        &[
            "NegativeIndex",
            "ListIndexOutOfBounds",
            "ListWindowOutOfBounds",
            "TextIndexOutOfBounds",
            "TextWindowOutOfBounds",
            "BytesIndexOutOfBounds",
            "TensorStoreOutOfBounds",
        ],
        &["MissingKey", "ChangedDuringIteration", "PushAtCapacity"],
        &[
            "RangeStep",
            "IntervalStep",
            "IntervalBoundsMonotonic",
            "IntervalClampEmpty",
        ],
        &[
            "DivideByZero",
            "Overflow",
            "ModulusDivideByZero",
            "NegativeShiftCount",
            "ShiftCountTooLarge",
            "NegativeExponent",
        ],
    ];
    assert_eq!(
        families.len(),
        5,
        "every ruled family reads from the source"
    );
    for (family, expected_variants) in families.iter().zip(expected) {
        let names: Vec<_> = family.variants.iter().map(|v| v.name).collect();
        assert_eq!(names, expected_variants, "{}", family.kind.latin());
    }
    let failed = &families[0].variants[0];
    assert_eq!(
        failed.fields,
        vec![
            ("from", crate::Primitive::String),
            ("to", crate::Primitive::String)
        ],
        "the conversion variant carries the per-site type names as text"
    );
    assert!(
        families[1..].iter().all(|family| family
            .variants
            .iter()
            .all(|variant| variant.fields.is_empty())),
        "the other four families declare bare variants"
    );
}

/// Every declared variant carries its permanent `ERRnnn` row.
#[test]
fn every_declared_variant_has_a_registry_code() {
    for family in crate::builtins::faults::read_families() {
        for variant in &family.variants {
            assert!(
                fault_code(family.kind.latin(), variant.name).is_some(),
                "{}.{} must keep a registered code",
                family.kind.latin(),
                variant.name
            );
        }
    }
    assert_eq!(
        FAULT_CODES.iter().filter(|c| c.family == "IoFault").count(),
        15,
        "the IoFault rows predate the prelude and stay untouched"
    );
}

/// Registering the prelude never consumes user definition ids.
#[test]
fn builtin_registration_keeps_user_ids_at_base() {
    let mut types = crate::TypeTable::new();
    let mut resolver = crate::Resolver::new();
    let mut interner = radix_lexer::Interner::new();
    crate::builtins::register(&mut resolver, &mut types, &mut interner);
    assert_eq!(
        resolver.fresh_def_id(),
        crate::DefId(crate::scope::USER_DEF_ID_BASE),
        "builtin registration must not consume user DefIds"
    );
}

/// Registration resolves every family as a builtin enum without any import.
#[test]
fn families_resolve_without_an_import() {
    let mut types = crate::TypeTable::new();
    let mut resolver = crate::Resolver::new();
    let mut interner = radix_lexer::Interner::new();
    crate::builtins::register(&mut resolver, &mut types, &mut interner);
    for kind in FaultFamilyKind::ALL {
        let name = interner.intern(kind.latin());
        let def_id = resolver
            .lookup_type(name)
            .filter(|def_id| def_id.is_builtin())
            .expect("the prelude registers the family");
        let symbol = resolver.get_symbol(def_id).expect("family symbol row");
        assert_eq!(symbol.kind, crate::SymbolKind::Enum, "{}", kind.latin());
        assert!(
            symbol.ty.is_some(),
            "the family names a type in annotations and ascriptions"
        );
    }
}

/// A program that names one family injects exactly that family's declaration.
#[test]
fn naming_one_family_injects_only_that_family() {
    let unit = analyze_source_la(concat!(
        "functio describa() → textus {\n",
        "    sit IndexFault culpa ← finge IndexFault.NegativeIndex\n",
        "    discerne culpa {\n",
        "        casu IndexFault.NegativeIndex {\n",
        "            redde \"negativum\"\n",
        "        }\n",
        "        ceterum {\n",
        "            redde \"alia\"\n",
        "        }\n",
        "    }\n",
        "}\n",
        "\n",
        "incipit {\n",
        "    nota describa()\n",
        "}\n",
    ));
    assert!(unit.is_ok(), "expected no errors: {:?}", unit.diagnostics);
    let module = unit.result.hir.as_ref().expect("analysis must lower HIR");
    let injected: Vec<_> = module
        .items
        .iter()
        .filter(|item| {
            matches!(&item.kind, HirItemKind::Enum(genus)
                if FaultFamilyKind::ALL.into_iter().any(|kind| unit.interner.resolve(genus.name) == kind.latin()))
        })
        .collect();
    assert_eq!(
        injected.len(),
        1,
        "only the named family ships with the module"
    );
    let HirItemKind::Enum(genus) = &injected[0].kind else {
        panic!("the injected item is an enum declaration");
    };
    assert_eq!(unit.interner.resolve(genus.name), "IndexFault");
    assert_eq!(
        genus.variants.len(),
        7,
        "the injected rows mirror the source"
    );
    assert!(
        injected[0].def_id.is_builtin(),
        "the injected declaration carries the registered builtin id"
    );
}

/// A conversion alone supplies the prelude metadata for its eventual fault payload.
#[test]
fn conversion_without_family_spelling_injects_conversion_fault() {
    let unit = analyze_source_la(concat!(
        "functio g(textus s) → signatus {\n",
        "    fac { redde s ↦ signatus } cape err { redde 0 }\n",
        "}\n",
    ));
    assert!(unit.is_ok(), "expected no errors: {:?}", unit.diagnostics);
    let module = unit.result.hir.as_ref().expect("analysis must lower HIR");
    let items = fault_items(module, &unit.interner);
    assert_eq!(items.len(), 1);
    assert!(items[0].def_id.is_builtin());
    let name = unit.interner.lookup("ConversioFault").unwrap();
    assert_eq!(
        unit.result.resolver.lookup_type(name),
        Some(items[0].def_id)
    );
    for kind in FaultFamilyKind::ALL.into_iter().skip(1) {
        assert!(
            unit.interner.lookup(kind.latin()).is_none(),
            "unrelated family {} was interned",
            kind.latin()
        );
    }
    let genus = fault_enum(items[0]);
    assert_eq!(unit.interner.resolve(genus.name), "ConversioFault");
    assert_eq!(genus.variants.len(), 2);
    assert_eq!(unit.interner.resolve(genus.variants[0].name), "Failed");
    assert_eq!(unit.interner.resolve(genus.variants[1].name), "OutOfRange");
}

/// A program that names no family injects no fault declaration.
#[test]
fn unused_families_inject_no_declaration() {
    let unit = analyze_source_la("incipit {\n    nota 42\n}\n");
    assert!(unit.is_ok(), "expected no errors: {:?}", unit.diagnostics);
    let module = unit.result.hir.as_ref().expect("analysis must lower HIR");
    assert!(fault_items(module, &unit.interner).is_empty());
}

/// A genus method whose declared name spells a family keeps analysis green:
/// the conservative scan counts every non-member identifier position (as in
/// the `forma` scan), so the declared spelling injects exactly that family,
/// while the member use `f.IndexFault()` adds nothing.
#[test]
fn family_named_method_injects_only_that_family_and_stays_green() {
    let mut unit = analyze_source_la(concat!(
        "genus Foedus {\n",
        "    functio IndexFault() → signatus {\n",
        "        redde 1\n",
        "    }\n",
        "}\n",
        "\n",
        "incipit {\n",
        "    sit Foedus f ← Foedus {}\n",
        "    nota f.IndexFault()\n",
        "}\n",
    ));
    assert!(unit.is_ok(), "expected no errors: {:?}", unit.diagnostics);
    let module = unit.result.hir.as_ref().expect("analysis must lower HIR");
    let items = fault_items(module, &unit.interner);
    assert_eq!(items.len(), 1, "exactly the spelled family injects");
    assert_eq!(
        fault_enum(items[0]).name,
        unit.interner.intern("IndexFault")
    );
}

/// Construction, matching, and payload binding check green without an import.
#[test]
fn constructed_conversion_fault_matches_with_payload_binding() {
    let unit = analyze_source_la(concat!(
        "functio describa() → textus {\n",
        "    sit ConversioFault culpa ← finge ConversioFault.Failed { from = \"text\", to = \"i32\" }\n",
        "    discerne culpa {\n",
        "        casu ConversioFault.Failed sit from, to {\n",
        "            redde from + \"→\" + to\n",
        "        }\n",
        "        casu ConversioFault.OutOfRange sit from, to {\n",
        "            redde \"extra\"\n",
        "        }\n",
        "        ceterum {\n",
        "            redde \"alia\"\n",
        "        }\n",
        "    }\n",
        "}\n",
        "\n",
        "incipit {\n",
        "    nota describa()\n",
        "}\n",
    ));
    assert!(unit.is_ok(), "expected no errors: {:?}", unit.diagnostics);
    let module = unit.result.hir.as_ref().expect("analysis must lower HIR");
    let items = fault_items(module, &unit.interner);
    assert_eq!(items.len(), 1, "only ConversioFault ships with the module");
    let genus = fault_enum(items[0]);
    assert_eq!(unit.interner.resolve(genus.name), "ConversioFault");
    let failed = &genus.variants[0];
    assert_eq!(unit.interner.resolve(failed.name), "Failed");
    let fields: Vec<_> = failed
        .fields
        .iter()
        .map(|f| unit.interner.resolve(f.name))
        .collect();
    assert_eq!(fields, vec!["from", "to"]);
}

/// The fault items of a module, if any were injected.
fn fault_items<'a>(module: &'a HirModule, interner: &radix_lexer::Interner) -> Vec<&'a HirItem> {
    module
        .items
        .iter()
        .filter(|item| {
            matches!(&item.kind, HirItemKind::Enum(genus)
                if FaultFamilyKind::ALL.into_iter().any(|kind| interner.resolve(genus.name) == kind.latin()))
        })
        .collect()
}

fn fault_enum(item: &HirItem) -> &HirEnum {
    let HirItemKind::Enum(genus) = &item.kind else {
        panic!("the fault item must be an enum declaration");
    };
    genus
}

/// Sink sites read one interned union type per registered family.
#[test]
fn family_type_interns_the_registered_union() {
    let mut types = crate::TypeTable::new();
    let mut resolver = crate::Resolver::new();
    let mut interner = radix_lexer::Interner::new();
    crate::builtins::register(&mut resolver, &mut types, &mut interner);
    for kind in FaultFamilyKind::ALL {
        let ty = family_type(&resolver, &mut types, &interner, kind)
            .unwrap_or_else(|| panic!("{} registers through the prelude", kind.latin()));
        let crate::Type::Enum(def_id) = types.get(ty) else {
            panic!("{} delivers an enum type to sinks", kind.latin());
        };
        assert!(
            def_id.is_builtin(),
            "{} keeps the builtin identity",
            kind.latin()
        );
    }
}

/// A family whose name a user declaration owns delivers no sink type.
#[test]
fn family_type_stays_unavailable_for_a_user_owned_name() {
    let mut types = crate::TypeTable::new();
    let mut resolver = crate::Resolver::new();
    let mut interner = radix_lexer::Interner::new();
    let name = interner.intern("IndexFault");
    let owner_def_id = resolver.fresh_def_id();
    let enum_def_id = resolver.fresh_def_id();
    let defined = resolver.define(crate::Symbol {
        def_id: owner_def_id,
        name,
        kind: crate::SymbolKind::Enum,
        ty: Some(types.intern(crate::Type::Enum(enum_def_id))),
        mutable: false,
        span: radix_lexer::Span::default(),
    });
    assert!(
        defined.is_ok(),
        "the user declaration precedes registration"
    );
    crate::builtins::register(&mut resolver, &mut types, &mut interner);
    assert!(
        family_type(&resolver, &mut types, &interner, FaultFamilyKind::Index).is_none(),
        "a user-owned family name delivers no sink type"
    );
}

/// Programs without any fault-family spelling skip prelude registration during analysis.
#[test]
fn register_for_analysis_skips_fault_families_when_unreferenced() {
    let mut types = crate::TypeTable::new();
    let mut resolver = crate::Resolver::new();
    let mut interner = radix_lexer::Interner::new();
    interner.intern("incipit");
    assert!(!super::program_may_use_faults(&interner));

    crate::builtins::register_for_analysis(&mut resolver, &mut types, &mut interner, true);
    for kind in FaultFamilyKind::ALL {
        assert!(
            interner.lookup(kind.latin()).is_none(),
            "skipping registration must not intern {}",
            kind.latin()
        );
        assert!(
            family_type(&resolver, &mut types, &interner, kind).is_none(),
            "unreferenced {} must not be registered",
            kind.latin()
        );
    }

    // Once any family spelling is present in the interner, analysis registration installs them.
    let mut with_fault_types = crate::TypeTable::new();
    let mut with_fault_resolver = crate::Resolver::new();
    let mut with_fault_interner = radix_lexer::Interner::new();
    with_fault_interner.intern("IndexFault");
    assert!(super::program_may_use_faults(&with_fault_interner));

    crate::builtins::register_for_analysis(
        &mut with_fault_resolver,
        &mut with_fault_types,
        &mut with_fault_interner,
        true,
    );
    assert!(
        family_type(
            &with_fault_resolver,
            &mut with_fault_types,
            &with_fault_interner,
            FaultFamilyKind::Index
        )
        .is_some(),
        "referenced fault family must be registered"
    );
}

/// Conversion-directed assignments (`↤`), field conversions, and loop binder conversions
/// seed `ConversioFault` even when no explicit `↦` expression appears in the module.
#[test]
fn conversion_assign_forms_seed_conversion_fault() {
    let cases = [
        concat!(
            "functio lege(valor raw) → signatus {\n",
            "    fac {\n",
            "        sit signatus n ↤ raw\n",
            "        redde n\n",
            "    }\n",
            "    cape err {\n",
            "        redde 0\n",
            "    }\n",
            "}\n",
        ),
        concat!(
            "genus Row {\n",
            "    sit signatus n\n",
            "}\n",
            "functio lege(valor raw) → Row {\n",
            "    fac {\n",
            "        redde Row { n ↤ raw }\n",
            "    }\n",
            "    cape err {\n",
            "        redde Row { n ← 0 }\n",
            "    }\n",
            "}\n",
        ),
        concat!(
            "functio lege(lista<valor> xs) → signatus {\n",
            "    fac {\n",
            "        itera ex xs sit n ↦ signatus {\n",
            "            redde n\n",
            "        }\n",
            "        redde 0\n",
            "    }\n",
            "    cape err {\n",
            "        redde 0\n",
            "    }\n",
            "}\n",
        ),
    ];
    for source in cases {
        let unit = analyze_source_la(source);
        assert!(
            unit.is_ok(),
            "conversion-assign form must register ConversioFault without E1956: {:?}\n{source}",
            unit.diagnostics
        );
        let module = unit.result.hir.as_ref().expect("analysis must lower HIR");
        let items = fault_items(module, &unit.interner);
        assert!(
            items
                .iter()
                .any(|item| unit.interner.resolve(fault_enum(item).name) == "ConversioFault"),
            "ConversioFault must be injected for:\n{source}"
        );
    }
}
