//! TEU3: Rust emit primaries for `@ commune` union fields.
//!
//! Construction prepends the shared field to every variant payload, match arms
//! bind it, and `e.message` reads it by matching every variant.

use super::*;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirEnum, HirId, HirItem, HirItemKind, HirModule, HirVariant, HirVariantField,
};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, Type, TypeTable};

fn span() -> Span {
    Span::new(0, 0)
}

// ── SCR-06: planned `@ commune` enum derive emission ────────────────────────

#[test]
fn planned_row_decides_shared_field_enum_derives() {
    use crate::representation_plan::{
        DeriveEligibility, IndexFidelity, RustDerives, RustRepresentationPlan,
        TypeRepresentationPlan,
    };
    use radix_types::CapabilityReason;

    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let span = span();
    let name = interner.intern("Status");
    let message = interner.intern("message");
    let ok = interner.intern("Ok");
    let number = types.primitive(Primitive::Int);

    let enum_def = DefId(9501);
    let enum_ty = types.intern(Type::Enum(enum_def));
    let hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: enum_def,
            kind: HirItemKind::Enum(HirEnum {
                name,
                type_params: Vec::new(),
                commune_fields: vec![HirVariantField {
                    name: message,
                    ty: number,
                    span,
                }],
                variants: vec![HirVariant {
                    def_id: DefId(9502),
                    name: ok,
                    fields: Vec::new(),
                    span,
                }],
            }),
            span,
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let row = |partial_eq: bool| TypeRepresentationPlan {
        derives: RustDerives {
            clone: DeriveEligibility::Eligible,
            copy: DeriveEligibility::Ineligible(CapabilityReason::MissingFact),
            partial_eq: if partial_eq {
                DeriveEligibility::Eligible
            } else {
                DeriveEligibility::Ineligible(CapabilityReason::MissingFact)
            },
            eq: DeriveEligibility::Ineligible(CapabilityReason::MissingFact),
            hash: DeriveEligibility::Eligible,
            debug: DeriveEligibility::Eligible,
        },
        const_generics: Vec::new(),
        index_fidelity: IndexFidelity::Unsupported(CapabilityReason::MissingFact),
        generic_bounds: Vec::new(),
    };

    // Proven rows: PartialEq + Hash + Debug render even though the fallback
    // never grants Hash.
    let mut plan = RustRepresentationPlan::default();
    plan.types.insert(enum_ty, row(true));
    let mut codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    codegen.set_representation_plan(plan);
    let code = codegen
        .generate(&hir, &types, &interner)
        .expect("planned enum emit succeeds")
        .code;
    assert!(
        code.contains("#[derive(Clone, PartialEq, Hash)]"),
        "derive line follows the proven plan row, including Hash:\n{code}"
    );
    assert!(
        code.contains("impl ::core::fmt::Debug for Status {")
            && code.contains(
                "Self::Ok { message: __f0 } => write!(f, \"Status.Ok {{ message = {:?} }}\", __f0),"
            ),
        "a discretio variant prints qualified with its declared (commune) fields (D2.8):\n{code}"
    );

    // Refused strict equality: PartialEq drops even though every field is
    // integer (the carrier fallback would grant it).
    let mut plan = RustRepresentationPlan::default();
    plan.types.insert(enum_ty, row(false));
    let mut codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    codegen.set_representation_plan(plan);
    let code = codegen
        .generate(&hir, &types, &interner)
        .expect("planned enum emit succeeds")
        .code;
    assert!(
        code.contains("#[derive(Clone, Hash)]"),
        "an unproven strict-equality row refuses PartialEq for the commune enum:\n{code}"
    );
}

// ── D2.8 (pr3): an all-unit enum prints `Type.Member`, no braces ────────────

#[test]
fn imported_nominal_equality_derives() {
    use crate::import_params::{
        ImportedEnumVariantInfo, ImportedNamespaceInfo, ImportedStructFieldInfo,
    };
    use radix_hir::{HirField, HirStruct};

    let mut interner = Interner::new();
    let carrier = interner.intern("Carrier");
    let field = interner.intern("values");
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let imported_struct = DefId(8001);
    let imported_enum = DefId(8002);
    let variant = DefId(8003);
    let struct_ty = types.intern(Type::Struct(imported_struct));
    let enum_ty = types.intern(Type::Enum(imported_enum));
    let list = types.array(struct_ty);
    let hir = HirModule {
        items: vec![HirItem {
            annotations: vec![],
            id: HirId(1),
            def_id: DefId(8004),
            span: span(),
            kind: HirItemKind::Struct(HirStruct {
                name: carrier,
                type_params: vec![],
                methods: vec![],
                implements: vec![],
                fields: vec![HirField {
                    def_id: DefId(8005),
                    name: field,
                    ty: list,
                    modifier: None,
                    sponte: false,
                    annotations: vec![],
                    init: None,
                    span: span(),
                }],
            }),
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    codegen.set_imported_namespace_info(ImportedNamespaceInfo {
        specialized_nominals: Default::default(),
        modules: Default::default(),
        function_params: Default::default(),
        word_policy_params: Default::default(),
        function_effects: Default::default(),
        exports: Default::default(),
        type_paths: [
            (imported_struct, "Imported".to_owned()),
            (imported_enum, "Choice".to_owned()),
            (variant, "Choice::A".to_owned()),
        ]
        .into_iter()
        .collect(),
        canonical_members: Default::default(),
        struct_fields: [(
            imported_struct,
            vec![ImportedStructFieldInfo {
                name: field,
                ty: enum_ty,
                optional: false,
                shared: false,
                type_params: vec![],
                init: None,
            }],
        )]
        .into_iter()
        .collect(),
        struct_methods: Default::default(),
        failable_method_defs: Default::default(),
        async_method_defs: Default::default(),
        mut_self_method_defs: Default::default(),
        method_return_types: Default::default(),
        method_err_types: Default::default(),
        method_params: Default::default(),
        interface_methods: Default::default(),
        enum_variants: [(
            variant,
            ImportedEnumVariantInfo {
                enum_def: imported_enum,
                fields: vec![field],
                field_types: vec![int],
                commune_fields: vec![],
                payload_unresolved: false,
            },
        )]
        .into_iter()
        .collect(),
    });
    let code = codegen.generate(&hir, &types, &interner).unwrap().code;
    let before = code
        .split("pub struct Carrier")
        .next()
        .expect("carrier declaration");
    assert!(
        before.lines().last().unwrap().contains("PartialEq"),
        "{code}"
    );
    let declaration = code
        .split("#[derive(Clone, PartialEq)]")
        .nth(1)
        .unwrap()
        .split("impl faber::FaberZero")
        .next()
        .unwrap();
    let harness = format!(
        r#"
        #[derive(Clone, PartialEq)] enum Choice {{ A(i64) }}
        #[derive(Clone, PartialEq)] struct Imported {{ value: Choice }}
        #[derive(Clone, PartialEq)] {declaration}
        fn main() {{
            let make = |n| Carrier {{ values: vec![Imported {{ value: Choice::A(n) }}] }};
            assert!(make(1) == make(1));
            assert!(make(1) != make(2));
        }}
    "#
    );
    let dir = std::env::temp_dir().join(format!("faber-equality-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("main.rs");
    let binary = dir.join("test");
    std::fs::write(&source, harness).unwrap();
    let output = std::process::Command::new("rustc")
        .arg(&source)
        .arg("-o")
        .arg(&binary)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let output = std::process::Command::new(&binary).output().unwrap();
    let _ = std::fs::remove_dir_all(dir);
    assert!(output.status.success());
}
