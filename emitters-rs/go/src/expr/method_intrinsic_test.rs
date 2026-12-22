//! The catalog-backed method-dispatch tables of the Go emitter.
//!
//! Each table keys a method name through `IntrinsicId`, so a name the catalog
//! does not own can only ever fall through to the ordinary Go receiver path.

use super::{
    carrier_method_is_supported, go_carrier_method_name, is_statement_form_mutator,
    sermo_view_helpers,
};
use radix_codegen_shared::runtime_api::{SERMO_AS_MEUS, SERMO_AS_TUUS, SERMO_MEUS, SERMO_TUUS};

/// Every name the statement-position mutator guard accepts, and nothing else.
const STATEMENT_FORM_MUTATORS: &[&str] = &[
    "appende",
    "extende",
    "adde",
    "pone",
    "subtrahe",
    "multiplica",
    "divida",
    "modula",
    "coniunge",
    "disiunge",
    "alterna",
    "sinistra",
    "dextra",
    "nega",
    "complementa",
    "inverte",
    "ordina",
];

/// Every name the `rt.VectorVector` / `rt.IntervallumIntervallum` carrier guard
/// accepts. The mutating forms are paired with their perfect passive twins.
const CARRIER_METHODS: &[&str] = &[
    "addita",
    "subtracta",
    "subtrahe",
    "multiplicata",
    "multiplica",
    "divisa",
    "divida",
    "dot",
    "cross",
    "inter",
    "union",
    "longitudo",
    "continet",
    "clamp",
    "subset",
    "subseteq",
    "supset",
    "supseteq",
];

#[test]
fn statement_form_mutators_are_exactly_the_catalog_mutators() {
    for name in STATEMENT_FORM_MUTATORS {
        assert!(is_statement_form_mutator(name), "{name} mutates in place");
    }
    for name in [
        "accipe",
        "sectio",
        "mappata",
        "filtrata",
        "summa",
        "inversa",
        "crea",
        "shift",
        "filter",
        "not_a_method",
    ] {
        assert!(
            !is_statement_form_mutator(name),
            "{name} is not a statement-form mutator"
        );
    }
}

#[test]
fn converted_dispatch_names_keep_their_catalog_ids() {
    use radix_intrinsics::IntrinsicId;
    // Every spelling a converted arm dispatches on, against the identity the
    // catalog gives it: a registry edit that moved a key would otherwise
    // silently widen or empty a table.
    let cases = [
        // Statement mutators, in-place list changes and numeric assignment
        // (stmt.rs).
        ("appende", IntrinsicId::Append),
        ("extende", IntrinsicId::Extend),
        ("adde", IntrinsicId::Add),
        ("immerge", IntrinsicId::Sink),
        ("pone", IntrinsicId::Put),
        ("ponde", IntrinsicId::Set),
        ("subtrahe", IntrinsicId::Subtract),
        ("multiplica", IntrinsicId::Multiply),
        ("divida", IntrinsicId::Divide),
        ("modula", IntrinsicId::ModuloAssign),
        ("coniunge", IntrinsicId::BitAndAssign),
        ("disiunge", IntrinsicId::BitOrAssign),
        ("alterna", IntrinsicId::Flip),
        ("sinistra", IntrinsicId::ShiftLeft),
        ("dextra", IntrinsicId::ShiftRight),
        ("nega", IntrinsicId::Negate),
        ("complementa", IntrinsicId::Complement),
        ("ordina", IntrinsicId::Sort),
        ("inverte", IntrinsicId::Reverse),
        // The alias-hazard table of length-changing list methods.
        ("decapita", IntrinsicId::RemoveFirst),
        ("detrahe", IntrinsicId::RemoveLast),
        // Matrix and shaped method twins (expr/ops.rs).
        ("transpose", IntrinsicId::Transpose),
        ("inversa", IntrinsicId::Invert),
        ("addita", IntrinsicId::Added),
        ("matmul", IntrinsicId::Matmul),
        ("applica", IntrinsicId::Apply),
        ("maximus", IntrinsicId::Maximum),
        ("minimus", IntrinsicId::Minimum),
        // The `inf` method twins (expr/inf.rs) and the exact list sum
        // (expr/exact.rs).
        ("abs", IntrinsicId::Abs),
        ("power", IntrinsicId::Power),
        ("summa", IntrinsicId::Sum),
        ("sign", IntrinsicId::Sign),
    ];
    for (name, id) in cases {
        assert_eq!(super::method_intrinsic(name), Some(id), "{name}");
    }
    // Neighbouring rows are distinct identities: a table that collapsed two of
    // them would accept a method it must not.
    for (left, right) in [
        ("appende", "extende"),
        ("pone", "ponde"),
        ("adde", "appende"),
        ("ordina", "inverte"),
        ("maximus", "minimus"),
        ("abs", "sign"),
    ] {
        assert_ne!(
            super::method_intrinsic(left),
            super::method_intrinsic(right),
            "{left}/{right} must not share an identity"
        );
    }
    // Names the catalog does not own feed no typed arm; `added` is the English
    // surface spelling the matrix method site keeps as an explicit alias.
    for name in ["not_a_method", "added", "swizzle"] {
        assert_eq!(super::method_intrinsic(name), None, "{name}");
    }
}

#[test]
fn carrier_methods_are_exactly_the_catalog_carrier_rows() {
    for name in CARRIER_METHODS {
        assert!(
            carrier_method_is_supported(name),
            "{name} is a carrier method"
        );
    }
    for name in [
        // `unio` is the set union; `union` is the shared-union carrier row. A
        // neighbouring set method must not slip into the carrier table.
        "unio",
        "intersectio",
        "differentia",
        "symmetrica",
        "accipe",
        "sectio",
        "mappata",
        "shift",
        "filter",
        "not_a_method",
    ] {
        assert!(
            !carrier_method_is_supported(name),
            "{name} is not a carrier method"
        );
    }
}

#[test]
fn carrier_method_names_keep_their_exported_go_spellings() {
    let cases = [
        ("subtracta", "Subtracta"),
        ("subtrahe", "Subtracta"),
        ("multiplicata", "Multiplicata"),
        ("multiplica", "Multiplicata"),
        ("divisa", "Divisa"),
        ("divida", "Divisa"),
        ("dot", "Productum"),
        ("cross", "Transversum"),
        ("shape", "Magnitudines"),
        ("count_nonzero", "Nonnihil"),
        ("reshape", "Forma"),
        ("flatten", "Planata"),
        ("mean", "Media"),
        ("transpose", "Transpone"),
        ("softmax", "Softmax"),
        ("clamp", "Coercere"),
    ];
    for (method, go_name) in cases {
        assert_eq!(go_carrier_method_name(method), go_name, "{method}");
    }
    // A name outside the carrier table keeps the ordinary capitalization
    // contract: `unio` is the set union, never the carrier `Union`.
    assert_eq!(go_carrier_method_name("unio"), "Unio");
    assert_eq!(go_carrier_method_name("accipe"), "Accipe");
    assert_eq!(go_carrier_method_name("shift"), "Shift");
}

#[test]
fn sermo_view_gate_reads_the_namespace_catalog_direction() {
    let send = radix_intrinsics::lookup_namespace_method_by_name("sermo", "meus")
        .expect("sermo.meus namespace row");
    assert_eq!(
        sermo_view_helpers(send),
        Some((&SERMO_MEUS, &SERMO_AS_MEUS))
    );
    let receive = radix_intrinsics::lookup_namespace_method_by_name("sermo", "tuus")
        .expect("sermo.tuus namespace row");
    assert_eq!(
        sermo_view_helpers(receive),
        Some((&SERMO_TUUS, &SERMO_AS_TUUS))
    );
    // The views are namespace constructors, not receiver methods: a reader that
    // inverted `method_intrinsic(...).is_none()` would accept every one of these.
    for name in ["meus", "tuus", "accipe", "fini", "cursor", "sectio"] {
        assert!(
            radix_intrinsics::lookup_namespace_method_by_name("sermo", name).is_none()
                || matches!(name, "meus" | "tuus"),
            "{name} is not a sermo view constructor"
        );
        assert_eq!(
            super::method_intrinsic(name).is_some(),
            !matches!(name, "meus" | "tuus"),
            "{name} catalog membership"
        );
    }
}

#[test]
fn sermo_view_dispatch_checks_receiver_method_and_arity() {
    use super::{MethodCall, try_generate_sermo_view_call};
    use crate::GoCodegen;
    use radix_codegen_shared::CodeWriter;
    use radix_hir::{HirCallArg, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule};
    use radix_lexer::{Interner, Span};
    use radix_types::{DefId, Primitive, Type, TypeTable};

    let mut interner = Interner::new();
    let sermo_name = interner.intern("sermo");
    let other_name = interner.intern("other");
    let names: Vec<_> = ["meus", "tuus", "accipe"]
        .iter()
        .map(|n| interner.intern(n))
        .collect();
    let mut types = TypeTable::new();
    let payload = types.primitive(Primitive::Int);
    let sermo = types.intern(Type::Struct(DefId(1)));
    let other = types.intern(Type::Struct(DefId(2)));
    let hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut codegen = GoCodegen::new(&hir, &types, &interner);
    codegen.register_external_def(DefId(1), sermo_name);
    codegen.register_external_def(DefId(2), other_name);
    let span = Span::new(0, 1);
    let argument = HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
            ty: Some(payload),
            span,
        },
        span,
    };
    let args = [argument];
    let type_args = [payload];
    for (name, ty, arity, expected) in [
        (0, Some(sermo), 0, Some("AsMeus")),
        (1, Some(sermo), 0, Some("AsTuus")),
        (2, Some(sermo), 0, None),
        (0, Some(other), 0, None),
        (1, None, 0, None),
        (0, Some(sermo), 1, None),
        (1, Some(sermo), 1, None),
    ] {
        let receiver = HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
            ty,
            span,
        };
        let call = MethodCall {
            method: names[name],
            type_args: &type_args,
            args: &args[..arity],
            result_ty: None,
        };
        let mut writer = CodeWriter::new();
        let accepted = try_generate_sermo_view_call(
            &codegen,
            &receiver,
            interner.resolve(names[name]),
            &call,
            &mut writer,
        )
        .unwrap();
        let output = writer.finish();
        assert_eq!(accepted, expected.is_some(), "case {name} {ty:?} {arity}");
        if let Some(helper) = expected {
            assert!(output.contains(helper), "{output}");
        } else {
            assert!(output.is_empty(), "{output}");
        }
    }
    let receiver = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
        ty: Some(sermo),
        span,
    };
    let call = MethodCall {
        method: names[0],
        type_args: &[],
        args: &[],
        result_ty: None,
    };
    assert!(
        try_generate_sermo_view_call(&codegen, &receiver, "meus", &call, &mut CodeWriter::new())
            .is_err()
    );
}

#[test]
fn apud_dispatch_distinguishes_list_and_matrix() {
    use super::{MethodCall, generate_method_call_expr};
    use crate::GoCodegen;
    use radix_codegen_shared::CodeWriter;
    use radix_hir::{
        HirArrayElement, HirCallArg, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule,
    };
    use radix_lexer::{Interner, Span};
    use radix_types::{Primitive, TypeTable};

    let mut interner = Interner::new();
    let method = interner.intern("apud");
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let list = types.array(number);
    let shape = types.unspecified_shape();
    let matrix = types.matrix_with_shape(number, shape);
    let bytes = types.primitive(Primitive::Bytes);
    let hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = GoCodegen::new(&hir, &types, &interner);
    let span = Span::new(0, 1);
    let int = || HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
        ty: Some(number),
        span,
    };
    for (ty, coords, expected) in [
        (list, false, "at: index out of range"),
        (matrix, true, "tensor get invalid index"),
    ] {
        let receiver = HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
            ty: Some(ty),
            span,
        };
        let index = if coords {
            HirExpression {
                id: HirId(3),
                kind: HirExpressionKind::Array(vec![
                    HirArrayElement::Expr(int()),
                    HirArrayElement::Expr(int()),
                ]),
                ty: Some(list),
                span,
            }
        } else {
            int()
        };
        let args = [HirCallArg {
            name: None,
            spread: false,
            marker: None,
            expr: index,
            span,
        }];
        let call = MethodCall {
            method,
            type_args: &[],
            args: &args,
            result_ty: Some(number),
        };
        let mut writer = CodeWriter::new();
        generate_method_call_expr(&codegen, &receiver, &call, &mut writer).unwrap();
        let output = writer.finish();
        assert!(output.contains(expected), "{output}");
    }
    for (ty, expected_issue) in [
        (bytes, "go_at_read_unsupported_not_yet"),
        (matrix, "go_matrix_index_unsupported_not_yet"),
    ] {
        let receiver = HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
            ty: Some(ty),
            span,
        };
        let args = [HirCallArg {
            name: None,
            spread: false,
            marker: None,
            expr: int(),
            span,
        }];
        let call = MethodCall {
            method,
            type_args: &[],
            args: &args,
            result_ty: Some(number),
        };
        let err = generate_method_call_expr(&codegen, &receiver, &call, &mut CodeWriter::new())
            .unwrap_err();
        assert!(
            err.args
                .iter()
                .any(|arg| arg.name == "issue" && arg.value == expected_issue),
            "{err:?}"
        );
    }
}

#[test]
fn matrix_checked_store_dispatch_and_coordinate_guard() {
    use super::{MethodCall, generate_method_call_expr};
    use crate::GoCodegen;
    use radix_codegen_shared::CodeWriter;
    use radix_hir::{
        HirArrayElement, HirCallArg, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule,
    };
    use radix_lexer::{Interner, Span};
    use radix_types::{Primitive, TypeTable};

    let mut interner = Interner::new();
    let set = interner.intern("ponde");
    let put = interner.intern("pone");
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let list = types.array(number);
    let shape = types.unspecified_shape();
    let matrix = types.matrix_with_shape(number, shape);
    let hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = GoCodegen::new(&hir, &types, &interner);
    let span = Span::new(0, 1);
    let int = || HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
        ty: Some(number),
        span,
    };
    let receiver = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
        ty: Some(matrix),
        span,
    };
    for (method, expected) in [(set, "tensor set invalid index"), (put, ").WriteAt(")] {
        let coordinates = HirExpression {
            id: HirId(3),
            kind: HirExpressionKind::Array(vec![
                HirArrayElement::Expr(int()),
                HirArrayElement::Expr(int()),
            ]),
            ty: Some(list),
            span,
        };
        let args = [
            HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: coordinates,
                span,
            },
            HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: int(),
                span,
            },
        ];
        let call = MethodCall {
            method,
            type_args: &[],
            args: &args,
            result_ty: None,
        };
        let mut writer = CodeWriter::new();
        generate_method_call_expr(&codegen, &receiver, &call, &mut writer).unwrap();
        let output = writer.finish();
        assert!(output.contains(expected), "{output}");
    }
    let args = [
        HirCallArg {
            name: None,
            spread: false,
            marker: None,
            expr: int(),
            span,
        },
        HirCallArg {
            name: None,
            spread: false,
            marker: None,
            expr: int(),
            span,
        },
    ];
    let call = MethodCall {
        method: set,
        type_args: &[],
        args: &args,
        result_ty: None,
    };
    let err =
        generate_method_call_expr(&codegen, &receiver, &call, &mut CodeWriter::new()).unwrap_err();
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "go_matrix_index_unsupported_not_yet"),
        "{err:?}"
    );
}

#[test]
fn failable_tensor_and_matrix_method_identity() {
    use crate::{GoCodegen, stmt::is_failable_tensor_method_call};
    use radix_hir::{HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule};
    use radix_lexer::{Interner, Span};
    use radix_types::{Primitive, TypeTable};

    let mut interner = Interner::new();
    let get = interner.intern("accipe");
    let set = interner.intern("ponde");
    let put = interner.intern("pone");
    let unknown = interner.intern("unknown");
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let shape = types.unspecified_shape();
    let tensor = types.tensor_with_shape(number, shape);
    let matrix = types.matrix_with_shape(number, shape);
    let hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = GoCodegen::new(&hir, &types, &interner);
    for (ty, method, expected) in [
        (tensor, get, true),
        (tensor, set, true),
        (tensor, put, false),
        (tensor, unknown, false),
        (matrix, get, false),
        (matrix, set, true),
        (matrix, put, false),
        (number, set, false),
    ] {
        let receiver = HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
            ty: Some(ty),
            span: Span::new(0, 1),
        };
        assert_eq!(
            is_failable_tensor_method_call(&codegen, &receiver, method),
            expected
        );
    }
}
