use super::*;
use radix_hir::{DefId, HirId, HirItem, HirItemKind, HirModule, HirTypeAlias};
use radix_lexer::{Interner, Span, Symbol};
use radix_types::{IndexExpr, Primitive};

#[test]
fn rooted_symbolic_integers_ignore_unused_and_follow_nested_types() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let width = types.intern_index(IndexExpr::Param(interner.intern("W")));
    let signed = types.symbolic_signed(width);
    let unsigned = types.symbolic_unsigned(width);
    let plain = types.primitive(Primitive::Int);
    assert_eq!(symbolic_int_in_types(&types, []), None);
    assert_eq!(symbolic_int_in_types(&types, [plain]), None);
    assert_eq!(symbolic_int_in_types(&types, [signed]), Some("signed[W]"));
    // The earliest root wins even when a later root has a different family.
    assert_eq!(
        symbolic_int_in_types(&types, [signed, unsigned]),
        Some("signed[W]")
    );
    assert_eq!(
        symbolic_int_in_types(&types, [unsigned, signed]),
        Some("unsigned[W]")
    );
    assert_eq!(
        symbolic_int_in_types(&types, [unsigned]),
        Some("unsigned[W]")
    );
    let array = types.intern(Type::Array(unsigned));
    let nested = types.intern(Type::Option(array));
    assert_eq!(symbolic_int_in_types(&types, [nested]), Some("unsigned[W]"));
    let mapping = types.intern(Type::Map(plain, signed));
    assert_eq!(symbolic_int_in_types(&types, [mapping]), Some("signed[W]"));
    let tuple = types.intern(Type::Tuple(vec![plain, nested]));
    assert_eq!(symbolic_int_in_types(&types, [tuple]), Some("unsigned[W]"));
}

fn empty_module() -> HirModule {
    HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn module_with_alias(name: Symbol, ty: TypeId) -> HirModule {
    HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::TypeAlias(HirTypeAlias {
                name,
                type_params: Vec::new(),
                ty,
            }),
            span: Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

#[test]
fn symbolic_integer_gate_reports_first_declaration_family() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let width = types.intern_index(IndexExpr::Param(interner.intern("W")));
    let signed = types.symbolic_signed(width);
    let unsigned = types.symbolic_unsigned(width);
    let nested = types.intern(Type::Option(unsigned));
    let mut hir = module_with_alias(interner.intern("First"), nested);
    hir.items
        .extend(module_with_alias(interner.intern("Second"), signed).items);

    for (expected, target) in [
        ("unsigned[W]", Target::HirRust),
        ("signed[W]", Target::HirTypeScript),
    ] {
        let err = reject_symbolic_int_type(&hir, &types, target)
            .expect_err("symbolic type must be refused");
        assert!(
            err.args
                .iter()
                .any(|arg| arg.name == "type" && arg.value == expected)
        );
        hir.items.reverse();
    }
}

#[test]
fn hir_roots_ignore_unmentioned_symbolic_integers_and_find_declared_ones() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let width = types.intern_index(IndexExpr::Param(interner.intern("W")));
    let signed = types.symbolic_signed(width);
    let plain = types.primitive(Primitive::Int);

    // The arena holds a symbolic integer, but the empty module mentions none.
    assert_eq!(symbolic_int_in_hir(&empty_module(), &types), None);

    // The arena holds a symbolic integer, but the module mentions only `num`.
    let mut unused = module_with_alias(interner.intern("Num"), plain);
    assert_eq!(symbolic_int_in_hir(&unused, &types), None);

    // The same unused arena succeeds through the shared gate for both emitters.
    assert!(
        reject_symbolic_int_type(&unused, &types, Target::HirRust).is_ok(),
        "an unmentioned symbolic integer must not block Rust emission"
    );
    assert!(
        reject_symbolic_int_type(&unused, &types, Target::HirTypeScript).is_ok(),
        "an unmentioned symbolic integer must not block TypeScript emission"
    );

    // A declaration that names the symbolic integer is a root.
    unused.items[0].kind = HirItemKind::TypeAlias(HirTypeAlias {
        name: interner.intern("Width"),
        type_params: Vec::new(),
        ty: signed,
    });
    assert_eq!(symbolic_int_in_hir(&unused, &types), Some("signed[W]"));

    let err = reject_symbolic_int_type(&unused, &types, Target::HirRust)
        .expect_err("a used symbolic integer must be refused");
    assert!(err.args.iter().any(
        |arg| arg.name == "issue" && arg.value == "param_int_width_target_unsupported_not_yet"
    ));
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "type" && arg.value == "signed[W]")
    );
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "target" && arg.value == "HirRust")
    );

    let sym_bits = types.symbolic_bits(width);
    unused.items[0].kind = HirItemKind::TypeAlias(HirTypeAlias {
        name: interner.intern("BitsWidth"),
        type_params: Vec::new(),
        ty: sym_bits,
    });
    assert_eq!(symbolic_int_in_hir(&unused, &types), Some("bits[W]"));
    let bits_err = reject_symbolic_int_type(&unused, &types, Target::HirRust)
        .expect_err("a used symbolic bits type must be refused");
    assert!(
        bits_err
            .args
            .iter()
            .any(|arg| arg.name == "issue"
                && arg.value == "non_byte_bits_target_unsupported_not_yet")
    );
    assert!(
        bits_err
            .args
            .iter()
            .any(|arg| arg.name == "type" && arg.value == "bits[W]")
    );
}
