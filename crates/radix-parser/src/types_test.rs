//! Tests for type-expression parsing: sugar forms, parameterized types, error diagnostics.
//!
//! Contract: each type form produces the expected `TypeExprKind` variant or a structured diagnostic.

use crate::ParseErrorKind;
use crate::test_support::args_have_no_legacy_message;
use crate::test_support::{parse_ok_la, parse_program_la};
use radix_syntax::{ClassMemberKind, ExprKind, GenericArgExpr, ShapeExpr, StmtKind, TypeExprKind};

fn parse_errors_include_issue(
    source: &str,
    kind: ParseErrorKind,
    id: radix_diagnostics::DiagnosticId,
) {
    let result = parse_program_la(source);
    let errors = result
        .errors
        .iter()
        .map(|err| (err.kind, err.args.clone()))
        .collect::<Vec<_>>();
    assert!(
        result
            .errors
            .iter()
            .any(|err| { err.kind == kind && err.diagnostic_id == Some(id) }),
        "expected {kind:?} parse error {id:?}, got {errors:?}"
    );
}

fn expect_expected_issue(source: &str, id: radix_diagnostics::DiagnosticId) -> crate::ParseError {
    let result = parse_program_la(source);
    let err = result
        .errors
        .into_iter()
        .find(|err| err.kind == ParseErrorKind::Expected && err.diagnostic_id == Some(id))
        .expect("structured expected diagnostic");
    assert!(
        args_have_no_legacy_message(&err.args),
        "migrated parser diagnostic should not choose prose at emit site"
    );
    err
}

fn generic_arg_type(arg: &radix_syntax::GenericArgExpr) -> &radix_syntax::TypeExpr {
    match arg {
        radix_syntax::GenericArgExpr::Type(ty) => ty,
        other => panic!("expected type generic argument, got {other:?}"),
    }
}

#[test]
fn policy_generic_argument_rejects_glyphs() {
    for source in [
        "functio f(Heap<signatus, via ∑> x) → vacuum {}",
        "incipit { sit Heap<signatus, via ∑> x ← empty }",
    ] {
        parse_errors_include_issue(
            source,
            ParseErrorKind::Expected,
            radix_diagnostics::DiagnosticId::ExpectedIdentifier,
        );
    }
}

#[test]
fn rejects_postfix_array_param_type() {
    let result = parse_program_la("functio sum(bivalens[] items) → bivalens { redde 0 }");
    assert!(
        !result.success(),
        "postfix array param type must be rejected, got {:?}",
        result.errors
    );
    assert!(result.errors.iter().any(|err| {
        err.kind == ParseErrorKind::Expected
            && err.diagnostic_id == Some(radix_diagnostics::DiagnosticId::ExpectedIdentifier)
    }));
}

#[test]
fn invalid_type_emits_vector_sugar_angle_bracket_form() {
    let source = "functio f(vf32<f32> value) → vacuum {}";
    let result = parse_program_la(source);
    let err = result
        .errors
        .iter()
        .find(|err| err.kind == ParseErrorKind::TypeInvalid)
        .expect("invalid type diagnostic");

    assert!(
        args_have_no_legacy_message(&err.args),
        "migrated diagnostic should not choose prose at emit site"
    );
    assert!(
        err.diagnostic_id == Some(radix_diagnostics::DiagnosticId::VectorSugarAngleBracketForm),
        "expected vector_sugar_angle_bracket_form issue, got {:?}",
        err.args
    );
    assert!(
        err.args.iter().all(|arg| arg.name != "sugar"),
        "non-shaped-sugar issue should not carry a sugar discriminator, got {:?}",
        err.args
    );
}

#[test]
fn invalid_type_tensor_sugar_angle_form_carries_sugar_discriminator() {
    let source = "functio f(tf32<f32> value) → vacuum {}";
    let result = parse_program_la(source);
    let err = result
        .errors
        .iter()
        .find(|err| err.kind == ParseErrorKind::TypeInvalid)
        .expect("invalid type diagnostic");

    assert!(
        args_have_no_legacy_message(&err.args),
        "migrated diagnostic should not choose prose at emit site"
    );
    assert!(
        err.diagnostic_id == Some(radix_diagnostics::DiagnosticId::TypeSugarAngleBracketForm),
        "expected type_sugar_angle_bracket_form issue, got {:?}",
        err.args
    );
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "sugar" && arg.value == "tensor"),
        "tensor sugar angle form should carry sugar=tensor, got {:?}",
        err.args
    );
}

#[test]
fn parses_own_and_copy_type_position_markers() {
    let result = parse_ok_la(
        "sit lista<signatus> owned ← own vacua\nsit lista<signatus> copied ← copy vacua",
    );
    let program = result.program.as_ref().expect("program");
    let StmtKind::Var(owned) = &program.statements[0].kind else {
        panic!("expected owned binding");
    };
    let StmtKind::Var(copied) = &program.statements[1].kind else {
        panic!("expected copied binding");
    };
    assert!(matches!(
        owned.ty.as_ref().expect("type").mode,
        Some(radix_syntax::TypeMode::Own)
    ));
    assert!(matches!(
        copied.ty.as_ref().expect("type").mode,
        Some(radix_syntax::TypeMode::Copy)
    ));
}

#[test]
fn parses_own_copy_markers_on_function_params() {
    let result =
        parse_ok_la("functio f(own lista<signatus> xs, copy lista<signatus> ys) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    assert!(matches!(
        func.params[0].ty.mode,
        Some(radix_syntax::TypeMode::Own)
    ));
    assert!(matches!(
        func.params[1].ty.mode,
        Some(radix_syntax::TypeMode::Copy)
    ));
}

#[test]
fn own_and_copy_remain_binding_names() {
    let _ = parse_ok_la("incipit { sit signatus own ← 1\n sit signatus copy ← 2 }");
}

#[test]
fn parses_type_position_markers_on_fn_type_params() {
    let result = parse_ok_la(
        "typus Handler = (de textus, varia signatus, own lista<signatus>, copy textus) → vacuum",
    );
    let program = result.program.as_ref().expect("program");
    let StmtKind::TypeAlias(alias) = &program.statements[0].kind else {
        panic!("expected type alias");
    };
    let TypeExprKind::Func(func) = &alias.ty.kind else {
        panic!("expected fn type");
    };
    assert!(matches!(
        func.params[0].mode,
        Some(radix_syntax::TypeMode::Ref)
    ));
    assert!(matches!(
        func.params[1].mode,
        Some(radix_syntax::TypeMode::Mut)
    ));
    assert!(matches!(
        func.params[2].mode,
        Some(radix_syntax::TypeMode::Own)
    ));
    assert!(matches!(
        func.params[3].mode,
        Some(radix_syntax::TypeMode::Copy)
    ));
}

#[test]
fn parses_type_position_markers_on_closure_params() {
    let result = parse_ok_la("sit _ f ← functio (de textus x, own lista<signatus> xs) ∴ xs");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Var(binding) = &program.statements[0].kind else {
        panic!("expected fixum");
    };
    let ExprKind::Closure(clausura) = &binding.init.as_ref().expect("init").kind else {
        panic!("expected clausura");
    };
    assert!(matches!(
        clausura.params[0].ty.mode,
        Some(radix_syntax::TypeMode::Ref)
    ));
    assert!(matches!(
        clausura.params[1].ty.mode,
        Some(radix_syntax::TypeMode::Own)
    ));
}

#[test]
fn union_type_preserves_member_modes_when_flattening() {
    let result = parse_ok_la("typus MaybeBorrow = de textus ∪ nihil");
    let program = result.program.as_ref().expect("program");
    let StmtKind::TypeAlias(alias) = &program.statements[0].kind else {
        panic!("expected type alias");
    };

    let TypeExprKind::Union(members) = &alias.ty.kind else {
        panic!("expected union type");
    };
    assert_eq!(members.len(), 2);
    assert!(matches!(members[0].mode, Some(radix_syntax::TypeMode::Ref)));
    assert!(members[1].mode.is_none());

    let TypeExprKind::Named(name, _) = &members[1].kind else {
        panic!("expected named nihil member");
    };
    assert_eq!(result.interner.resolve(name.name), "nihil");
}

#[test]
fn function_type_arrow_is_greedy_over_union_tail() {
    // The return type consumes `∪ nihil`, so the union sits inside the arrow
    // and the function type itself is not a union member.
    let result = parse_ok_la("typus Probe = (signatus) → signatus ∪ nihil");
    let program = result.program.as_ref().expect("program");
    let StmtKind::TypeAlias(alias) = &program.statements[0].kind else {
        panic!("expected type alias");
    };
    let TypeExprKind::Func(func) = &alias.ty.kind else {
        panic!(
            "expected function type at the top level, got {:?}",
            alias.ty.kind
        );
    };
    let TypeExprKind::Union(members) = &func.ret.kind else {
        panic!("expected union return type, got {:?}", func.ret.kind);
    };
    assert_eq!(members.len(), 2);
    assert!(
        matches!(&members[0].kind, TypeExprKind::Named(n, _) if result.interner.resolve(n.name) == "signatus")
    );
    assert!(
        matches!(&members[1].kind, TypeExprKind::Named(n, _) if result.interner.resolve(n.name) == "nihil")
    );
}

#[test]
fn parses_tensor_with_literal_and_infer_shape() {
    let result = parse_ok_la("functio f(tensor<f32, [2, 3]> value) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let ty = &func.params[0].ty;
    let TypeExprKind::Tensor(elem, figura) = &ty.kind else {
        panic!("expected tensor type");
    };
    let TypeExprKind::Named(elem_name, _) = &elem.kind else {
        panic!("expected element type");
    };
    assert_eq!(result.interner.resolve(elem_name.name), "f32");
    let ShapeExpr::Tuple(dims) = figura else {
        panic!("expected tuple figura");
    };
    assert!(matches!(dims[0], ShapeExpr::Literal(2)));
    assert!(matches!(dims[1], ShapeExpr::Literal(3)));
}

#[test]
fn parses_bare_length_ranges_only_in_tensor_shape_slots() {
    let result = parse_ok_la("functio f<magnitudo R>(tensor<f32, [R, 1 … ∞]> value) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Tensor(_, ShapeExpr::Tuple(dims)) = &func.params[0].ty.kind else {
        panic!("expected tensor shape tuple");
    };
    assert!(matches!(dims[0], ShapeExpr::Var(_)));
    let ShapeExpr::Range(range) = &dims[1] else {
        panic!("expected bare length range");
    };
    assert!(!range.sized);

    let rejected = parse_program_la("functio f(vector<f32, [1 … ∞]> value) → vacuum {}");
    assert!(
        rejected.errors.iter().any(|error| error.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::ShapeRangeRequiresTensorShape)),
        "expected named refusal outside a tensor shape: {:?}",
        rejected.errors
    );
}

#[test]
fn parses_tensor_shape_length_range_through_width_sugar() {
    let result = parse_ok_la("functio f(tf32[_, 1 ‥ 5] value) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Tensor(_, ShapeExpr::Tuple(dims)) = &func.params[0].ty.kind else {
        panic!("expected tensor sugar shape");
    };
    assert!(matches!(dims[0], ShapeExpr::Infer));
    assert!(matches!(dims[1], ShapeExpr::Range(_)));
}

#[test]
fn parses_affine_tensor_dimensions_with_division_precedence() {
    let result = parse_ok_la("functio f(tensor<f32, [N - 1, D / 2 + 3]> value) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Tensor(_, ShapeExpr::Tuple(dims)) = &func.params[0].ty.kind else {
        panic!("expected tensor shape tuple");
    };
    assert!(matches!(&dims[0], ShapeExpr::Subtract(_, 1)));
    let ShapeExpr::Add(divided, 3) = &dims[1] else {
        panic!("expected addition after division");
    };
    assert!(matches!(divided.as_ref(), ShapeExpr::Divide(_, 2)));
}

#[test]
fn parses_atomic_with_single_element_type() {
    let result = parse_ok_la("functio f(atomic<i32> cell) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Atomic(elem) = &func.params[0].ty.kind else {
        panic!("expected atomic type");
    };
    let TypeExprKind::Named(elem_name, _) = &elem.kind else {
        panic!("expected atomic element type");
    };
    assert_eq!(result.interner.resolve(elem_name.name), "i32");
}

#[test]
fn atomic_extra_type_parameter_emits_structured_expected_issue() {
    let source = "functio f(atomic<i32, u32> cell) → vacuum {}";
    expect_expected_issue(source, radix_diagnostics::DiagnosticId::AtomicSingleElement);
}

#[test]
fn parses_list_infer_element_hole() {
    let result = parse_ok_la("functio f(lista<_> value) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let ty = &func.params[0].ty;
    let TypeExprKind::Named(name, params) = &ty.kind else {
        panic!("expected lista type");
    };
    assert_eq!(result.interner.resolve(name.name), "lista");
    assert!(matches!(
        generic_arg_type(&params[0]).kind,
        TypeExprKind::Infer
    ));
}

#[test]
fn types_test_parses_queue_and_stack_bounded_type_forms() {
    let cases: &[(&str, &str, &[&str])] = &[
        ("typus X = queue<signatus>", "queue", &["signatus"]),
        ("typus X = queue<signatus, 8>", "queue", &["signatus", "8"]),
        ("typus X = stack<textus>", "stack", &["textus"]),
        ("typus X = stack<textus, 8>", "stack", &["textus", "8"]),
    ];
    for (source, type_name, expected_params) in cases {
        let result = parse_ok_la(source);
        let program = result.program.as_ref().expect("program");
        let StmtKind::TypeAlias(alias) = &program.statements[0].kind else {
            panic!("expected type alias in {source}");
        };
        let TypeExprKind::Named(name, params) = &alias.ty.kind else {
            panic!("expected named type in {source}");
        };
        assert_eq!(result.interner.resolve(name.name), *type_name);
        assert_eq!(params.len(), expected_params.len());
        for (param, expected) in params.iter().zip(expected_params.iter().copied()) {
            match (param, expected) {
                (GenericArgExpr::Type(ty), expected) => {
                    let TypeExprKind::Named(name, _) = &ty.kind else {
                        panic!("expected named generic type argument, got {:?}", ty.kind);
                    };
                    assert_eq!(result.interner.resolve(name.name), expected);
                }
                (GenericArgExpr::Name(name), expected) => {
                    assert_eq!(result.interner.resolve(name.name), expected);
                }
                (GenericArgExpr::Size(ShapeExpr::Literal(value)), "8") => {
                    assert_eq!(*value, 8);
                }
                (other, expected) => {
                    panic!("unexpected queue/stack argument {other:?}, expected {expected}")
                }
            }
        }
    }
}

#[test]
fn types_test_parses_proposed_bounded_type_forms() {
    let cases: &[(&str, &str, &[&str])] = &[
        ("typus X = lista<signatus, 8>", "lista", &["signatus", "8"]),
        ("typus X = textus<8>", "textus", &["8"]),
        ("typus X = ascii<8>", "ascii", &["8"]),
    ];
    for (source, type_name, expected_params) in cases {
        let result = parse_ok_la(source);
        let program = result.program.as_ref().expect("program");
        let StmtKind::TypeAlias(alias) = &program.statements[0].kind else {
            panic!("expected type alias in {source}");
        };
        let TypeExprKind::Named(name, params) = &alias.ty.kind else {
            panic!("expected named type in {source}");
        };
        assert_eq!(result.interner.resolve(name.name), *type_name);
        assert_eq!(params.len(), expected_params.len(), "{source}");
        for (param, expected) in params.iter().zip(expected_params.iter()) {
            let TypeExprKind::Named(param_name, nested) = &generic_arg_type(param).kind else {
                panic!("expected named type argument in {source}");
            };
            assert!(nested.is_empty(), "{source}");
            assert_eq!(result.interner.resolve(param_name.name), *expected);
        }
    }
}

#[test]
fn parses_qualified_type_path() {
    let result = parse_ok_la("functio f(terminus.Terminus value) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Qualified(path, params) = &func.params[0].ty.kind else {
        panic!("expected qualified type");
    };
    assert!(params.is_empty());
    assert_eq!(path.len(), 2);
    assert_eq!(result.interner.resolve(path[0].name), "terminus");
    assert_eq!(result.interner.resolve(path[1].name), "Terminus");
}

#[test]
fn parses_tensor_with_infer_shape_hole() {
    let result = parse_ok_la("functio f(tensor<f32, _> value) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Tensor(_, figura) = &func.params[0].ty.kind else {
        panic!("expected tensor type");
    };
    assert!(matches!(figura, ShapeExpr::Infer));
}

#[test]
fn rejects_tensor_without_shape() {
    parse_errors_include_issue(
        "functio f(tensor<f32> value) → vacuum {}",
        ParseErrorKind::Expected,
        radix_diagnostics::DiagnosticId::TensorShapeAfterElement,
    );
}

#[test]
fn tensor_without_shape_preserves_precise_message() {
    let source = "functio f(tensor<f32> value) → vacuum {}";
    expect_expected_issue(
        source,
        radix_diagnostics::DiagnosticId::TensorShapeAfterElement,
    );
}

#[test]
fn sparsa_without_shape_emits_structured_expected_issue() {
    let source = "functio f(sparsa<f32> value) → vacuum {}";
    expect_expected_issue(
        source,
        radix_diagnostics::DiagnosticId::SparsaShapeAfterElement,
    );
}

#[test]
fn vector_without_width_emits_structured_expected_issue() {
    let source = "functio f(vector<f32> value) → vacuum {}";
    expect_expected_issue(
        source,
        radix_diagnostics::DiagnosticId::VectorWidthAfterElement,
    );
}

#[test]
fn matrix_without_shape_emits_structured_expected_issue() {
    let source = "functio f(matrix<f32> value) → vacuum {}";
    expect_expected_issue(
        source,
        radix_diagnostics::DiagnosticId::MatrixShapeAfterElement,
    );
}

#[test]
fn generic_applied_arg_preserves_literal_as_source_value() {
    let result = parse_ok_la("typus Vector = Box<3>");
    let program = result.program.as_ref().expect("program");
    let StmtKind::TypeAlias(alias) = &program.statements[0].kind else {
        panic!("expected type alias");
    };
    let TypeExprKind::Named(_, params) = &alias.ty.kind else {
        panic!("expected named application");
    };
    assert!(matches!(
        params[0],
        GenericArgExpr::Size(ShapeExpr::Literal(3)),
    ));
}

#[test]
fn parses_tensor_sugar_with_infer_shape() {
    let result = parse_ok_la("functio f(tf32 value) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Tensor(elem, figura) = &func.params[0].ty.kind else {
        panic!("expected tensor sugar type");
    };
    let TypeExprKind::Named(elem_name, _) = &elem.kind else {
        panic!("expected width element type");
    };
    assert_eq!(result.interner.resolve(elem_name.name), "f32");
    assert!(matches!(figura, ShapeExpr::Infer));
}

#[test]
fn parses_tensor_sugar_with_bracket_shape() {
    let result = parse_ok_la("functio f(ti64[2, 3] value) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Tensor(elem, figura) = &func.params[0].ty.kind else {
        panic!("expected tensor sugar type");
    };
    let TypeExprKind::Named(elem_name, _) = &elem.kind else {
        panic!("expected width element type");
    };
    assert_eq!(result.interner.resolve(elem_name.name), "i64");
    let ShapeExpr::Tuple(dims) = figura else {
        panic!("expected tuple figura");
    };
    assert!(matches!(dims[0], ShapeExpr::Literal(2)));
    assert!(matches!(dims[1], ShapeExpr::Literal(3)));
}

#[test]
fn parses_vector_long_form() {
    let result = parse_ok_la("functio f(vector<f32, magnitudo 4> a) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Vector(elem, width) = &func.params[0].ty.kind else {
        panic!("expected vector long form");
    };
    let TypeExprKind::Named(elem_name, elem_params) = &elem.kind else {
        panic!("expected element type");
    };
    assert_eq!(result.interner.resolve(elem_name.name), "f32");
    assert!(elem_params.is_empty());
    // The long form's lane count follows the `magnitudo` marker.
    let ShapeExpr::Lift(extent) = width else {
        panic!("expected a spelled size lift");
    };
    assert!(matches!(**extent, radix_syntax::LiftExtent::Literal(4)));
}

#[test]
fn parses_vector_sugar_bracket_form() {
    let result = parse_ok_la("functio f(vf32[4] b) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Vector(sugar_elem, sugar_width) = &func.params[0].ty.kind else {
        panic!("expected vector sugar type");
    };
    let TypeExprKind::Named(sugar_elem_name, _) = &sugar_elem.kind else {
        panic!("expected sugar element");
    };
    assert_eq!(result.interner.resolve(sugar_elem_name.name), "f32");
    let ShapeExpr::Tuple(dims) = sugar_width else {
        panic!("expected bracket width");
    };
    assert!(matches!(dims[0], ShapeExpr::Literal(4)));
}

#[test]
fn parses_matrix_long_form() {
    let result = parse_ok_la("functio f(matrix<f32, [4, 4]> a) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Matrix(elem, shape) = &func.params[0].ty.kind else {
        panic!("expected matrix long form");
    };
    let TypeExprKind::Named(elem_name, elem_params) = &elem.kind else {
        panic!("expected element type");
    };
    assert_eq!(result.interner.resolve(elem_name.name), "f32");
    assert!(elem_params.is_empty());
    let ShapeExpr::Tuple(dims) = shape else {
        panic!("expected matrix shape");
    };
    assert!(matches!(dims[0], ShapeExpr::Literal(4)));
    assert!(matches!(dims[1], ShapeExpr::Literal(4)));
}

#[test]
fn parses_matrix_sugar_bracket_form() {
    let result = parse_ok_la("functio f(mf32[3, 2] b) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Matrix(sugar_elem, sugar_shape) = &func.params[0].ty.kind else {
        panic!("expected matrix sugar type");
    };
    let TypeExprKind::Named(sugar_elem_name, _) = &sugar_elem.kind else {
        panic!("expected sugar element");
    };
    assert_eq!(result.interner.resolve(sugar_elem_name.name), "f32");
    let ShapeExpr::Tuple(dims) = sugar_shape else {
        panic!("expected matrix sugar shape");
    };
    assert!(matches!(dims[0], ShapeExpr::Literal(3)));
    assert!(matches!(dims[1], ShapeExpr::Literal(2)));
}

#[test]
fn matrix_sugar_requires_bracket_shape() {
    parse_errors_include_issue(
        "functio f(mf32 value) → vacuum {}",
        ParseErrorKind::TypeInvalid,
        radix_diagnostics::DiagnosticId::MatrixSugarMissingShape,
    );
}

#[test]
fn parses_tensor_sugar_rank_zero_brackets() {
    let result = parse_ok_la("functio f(tf32[] value) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Tensor(_, figura) = &func.params[0].ty.kind else {
        panic!("expected tensor sugar type");
    };
    let ShapeExpr::Tuple(dims) = figura else {
        panic!("expected rank-0 tuple figura");
    };
    assert!(dims.is_empty());
}

#[test]
fn parses_sparsa_sugar_with_infer_shape() {
    let result = parse_ok_la("functio f(sf32 value) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Sparse(elem, figura) = &func.params[0].ty.kind else {
        panic!("expected sparsa sugar type");
    };
    let TypeExprKind::Named(elem_name, _) = &elem.kind else {
        panic!("expected width element type");
    };
    assert_eq!(result.interner.resolve(elem_name.name), "f32");
    assert!(matches!(figura, ShapeExpr::Infer));
}

#[test]
fn parses_sparsa_sugar_with_bracket_shape() {
    let result = parse_ok_la("functio f(si64[N] value) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Sparse(elem, figura) = &func.params[0].ty.kind else {
        panic!("expected sparsa sugar type");
    };
    let TypeExprKind::Named(elem_name, _) = &elem.kind else {
        panic!("expected width element type");
    };
    assert_eq!(result.interner.resolve(elem_name.name), "i64");
    let ShapeExpr::Tuple(dims) = figura else {
        panic!("expected tuple figura");
    };
    assert!(matches!(dims[0], ShapeExpr::Var(_)));
}

#[test]
fn parses_sparsa_sugar_rank_zero_brackets() {
    let result = parse_ok_la("functio f(sf64[] value) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Sparse(_, figura) = &func.params[0].ty.kind else {
        panic!("expected sparsa sugar type");
    };
    let ShapeExpr::Tuple(dims) = figura else {
        panic!("expected rank-0 tuple figura");
    };
    assert!(dims.is_empty());
}

#[test]
fn parses_sparsa_sugar_unsigned_width() {
    let result = parse_ok_la("functio f(su32[4] value) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Sparse(elem, figura) = &func.params[0].ty.kind else {
        panic!("expected sparsa sugar type");
    };
    let TypeExprKind::Named(elem_name, _) = &elem.kind else {
        panic!("expected width element type");
    };
    assert_eq!(result.interner.resolve(elem_name.name), "u32");
    let ShapeExpr::Tuple(dims) = figura else {
        panic!("expected tuple figura");
    };
    assert!(matches!(dims[0], ShapeExpr::Literal(4)));
}

#[test]
fn rejects_sparsa_sugar_angle_bracket_form() {
    parse_errors_include_issue(
        "functio f(sf32<f32> value) → vacuum {}",
        ParseErrorKind::TypeInvalid,
        radix_diagnostics::DiagnosticId::TypeSugarAngleBracketForm,
    );
}

#[test]
fn parses_standalone_width_marker_type() {
    let result = parse_ok_la("functio f(f32 value) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Named(name, params) = &func.params[0].ty.kind else {
        panic!("expected named width type");
    };
    assert_eq!(result.interner.resolve(name.name), "f32");
    assert!(params.is_empty());
}

#[test]
fn rejects_tensor_sugar_angle_bracket_form() {
    parse_errors_include_issue(
        "functio f(tf32<f32> value) → vacuum {}",
        ParseErrorKind::TypeInvalid,
        radix_diagnostics::DiagnosticId::TypeSugarAngleBracketForm,
    );
}

#[test]
fn parses_list_sugar_unsigned_width() {
    let result = parse_ok_la("functio f(lu32 rows) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Named(list, params) = &func.params[0].ty.kind else {
        panic!("expected lista sugar desugar");
    };
    assert_eq!(result.interner.resolve(list.name), "lista");
    assert_eq!(params.len(), 1);
    let TypeExprKind::Named(elem, _) = &generic_arg_type(&params[0]).kind else {
        panic!("expected width element");
    };
    assert_eq!(result.interner.resolve(elem.name), "u32");
}

#[test]
fn parses_list_sugar_float_width() {
    let result = parse_ok_la("functio f(lf32 flat) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Named(list, params) = &func.params[0].ty.kind else {
        panic!("expected lista sugar desugar");
    };
    assert_eq!(result.interner.resolve(list.name), "lista");
    let TypeExprKind::Named(elem, _) = &generic_arg_type(&params[0]).kind else {
        panic!("expected width element");
    };
    assert_eq!(result.interner.resolve(elem.name), "f32");
}

#[test]
fn parses_list_sugar_bits_widths() {
    for marker in ["b8", "b16", "b32", "b64"] {
        let result = parse_ok_la(&format!("functio f(l{marker} rows) → vacuum {{}}"));
        let program = result.program.as_ref().expect("program");
        let StmtKind::Func(func) = &program.statements[0].kind else {
            panic!("expected function");
        };
        let ty = &func.params[0].ty;
        assert_eq!(ty.form, radix_syntax::TypeFormLevel::SHORT);
        let TypeExprKind::Named(list, params) = &ty.kind else {
            panic!("expected lista sugar desugar");
        };
        assert_eq!(result.interner.resolve(list.name), "lista");
        assert_eq!(params.len(), 1);
        let child = generic_arg_type(&params[0]);
        assert_eq!(child.form, radix_syntax::TypeFormLevel::SHORT);
        let TypeExprKind::Named(elem, elem_params) = &child.kind else {
            panic!("expected bits element");
        };
        assert_eq!(result.interner.resolve(elem.name), marker);
        assert!(elem_params.is_empty());
    }
}

#[test]
fn bits_sugar_other_prefixes_remain_ordinary_type_names() {
    for name in ["tb8", "sb8", "vb8", "mb8"] {
        let result = parse_ok_la(&format!("functio f({name} rows) → vacuum {{}}"));
        let program = result.program.as_ref().expect("program");
        let StmtKind::Func(func) = &program.statements[0].kind else {
            panic!("expected function");
        };
        let TypeExprKind::Named(ty, params) = &func.params[0].ty.kind else {
            panic!("expected an ordinary type name");
        };
        assert_eq!(result.interner.resolve(ty.name), name);
        assert!(params.is_empty());
    }
}

#[test]
fn rejects_list_bits_sugar_arguments_and_shape() {
    for name in ["lb8", "lb16", "lb32", "lb64"] {
        parse_errors_include_issue(
            &format!("functio f({name}<b8> rows) → vacuum {{}}"),
            ParseErrorKind::TypeInvalid,
            radix_diagnostics::DiagnosticId::ListSugarAngleBracketForm,
        );
        parse_errors_include_issue(
            &format!("functio f({name}[] rows) → vacuum {{}}"),
            ParseErrorKind::TypeInvalid,
            radix_diagnostics::DiagnosticId::ListSugarBracketForm,
        );
    }
}

#[test]
fn rejects_list_sugar_angle_bracket_form() {
    parse_errors_include_issue(
        "functio f(lu32<u32> rows) → vacuum {}",
        ParseErrorKind::TypeInvalid,
        radix_diagnostics::DiagnosticId::ListSugarAngleBracketForm,
    );
}

#[test]
fn rejects_list_sugar_bracket_suffix() {
    parse_errors_include_issue(
        "functio f(lu32[] rows) → vacuum {}",
        ParseErrorKind::TypeInvalid,
        radix_diagnostics::DiagnosticId::ListSugarBracketForm,
    );
}

#[test]
fn parses_sparsa_with_literal_shape() {
    let result = parse_ok_la("functio f(sparsa<f32, [2, 3]> value) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let ty = &func.params[0].ty;
    let TypeExprKind::Sparse(elem, figura) = &ty.kind else {
        panic!("expected sparsa type");
    };
    let TypeExprKind::Named(elem_name, _) = &elem.kind else {
        panic!("expected element type");
    };
    assert_eq!(result.interner.resolve(elem_name.name), "f32");
    let ShapeExpr::Tuple(dims) = figura else {
        panic!("expected tuple figura");
    };
    assert!(matches!(dims[0], ShapeExpr::Literal(2)));
    assert!(matches!(dims[1], ShapeExpr::Literal(3)));
}

#[test]
fn parses_sparsa_with_infer_shape_hole() {
    let result = parse_ok_la("functio f(sparsa<f32, _> value) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let ty = &func.params[0].ty;
    let TypeExprKind::Sparse(elem, figura) = &ty.kind else {
        panic!("expected sparsa type");
    };
    assert!(
        matches!(&elem.kind, TypeExprKind::Named(n, _) if result.interner.resolve(n.name) == "f32")
    );
    assert!(matches!(figura, ShapeExpr::Infer));
}

// =============================================================================
// iuncta tuple type
// =============================================================================

#[test]
fn parses_tuple_type_with_two_elements() {
    let result = parse_ok_la("functio f(iuncta<textus, signatus> pair) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Named(name, params) = &func.params[0].ty.kind else {
        panic!("expected iuncta type");
    };
    assert_eq!(result.interner.resolve(name.name), "iuncta");
    assert_eq!(params.len(), 2);
    let TypeExprKind::Named(first, _) = &generic_arg_type(&params[0]).kind else {
        panic!("expected first element type");
    };
    assert_eq!(result.interner.resolve(first.name), "textus");
    let TypeExprKind::Named(second, _) = &generic_arg_type(&params[1]).kind else {
        panic!("expected second element type");
    };
    assert_eq!(result.interner.resolve(second.name), "signatus");
}

#[test]
fn parses_labeled_and_unlabeled_tuple_type_arguments() {
    let result =
        parse_ok_la("functio f(iuncta<gx: textus, signatus, fixum: fractus> pair) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Named(name, params) = &func.params[0].ty.kind else {
        panic!("expected iuncta type");
    };
    assert_eq!(result.interner.resolve(name.name), "iuncta");
    assert_eq!(params.len(), 3);
    assert!(matches!(
        generic_arg_type(&params[0]).kind,
        TypeExprKind::Named(_, _)
    ));
    assert!(matches!(
        generic_arg_type(&params[1]).kind,
        TypeExprKind::Named(_, _)
    ));
    assert!(matches!(
        generic_arg_type(&params[2]).kind,
        TypeExprKind::Named(_, _)
    ));
    let gx = generic_arg_type(&params[0])
        .iuncta_label
        .as_ref()
        .expect("gx label");
    assert_eq!(result.interner.resolve(gx.name), "gx");
    assert!(generic_arg_type(&params[1]).iuncta_label.is_none());
    let fixum = generic_arg_type(&params[2])
        .iuncta_label
        .as_ref()
        .expect("fixum label");
    assert_eq!(result.interner.resolve(fixum.name), "fixum");
}

#[test]
fn parses_labeled_tuple_infer_argument() {
    let result = parse_ok_la("functio f(iuncta<loss: _, T> pair) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Named(_, params) = &func.params[0].ty.kind else {
        panic!("expected iuncta type");
    };
    assert!(matches!(
        generic_arg_type(&params[0]).kind,
        TypeExprKind::Infer
    ));
    assert!(matches!(
        generic_arg_type(&params[1]).kind,
        TypeExprKind::Named(_, _)
    ));
}

#[test]
fn rejects_duplicate_tuple_labels_at_the_duplicate_label() {
    let source = "functio f(iuncta<gx: f32, gx: signatus> pair) → vacuum {}";
    let result = parse_program_la(source);
    let error = result
        .errors
        .iter()
        .find(|error| {
            error.kind == ParseErrorKind::Expected
                && error.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::DuplicateTupleElementLabel)
        })
        .expect("duplicate label diagnostic");
    let duplicate_label_start =
        u32::try_from(source.rfind("gx").expect("duplicate label")).expect("offset fits u32");
    assert_eq!(error.span.start, duplicate_label_start);
    assert_eq!(error.span.end, duplicate_label_start + 2);
}

#[test]
fn rejects_tuple_label_spelling_on_call_site_type_arguments() {
    let source = "incipit { sit _ x ← f<gx: signatus>(x) }";
    let result = parse_program_la(source);
    let colon = u32::try_from(source.find(':').expect("label colon")).expect("offset fits u32");
    // The failed type-argument attempt falls back to the (retired) ASCII
    // comparison, which reports first; the label error is the one at the colon.
    let error = result
        .errors
        .iter()
        .find(|error| error.span.start == colon)
        .expect("call-site label must produce a parse error");
    assert_eq!(error.kind, ParseErrorKind::ExpressionInvalid);
}

#[test]
fn unlabeled_tuple_elements_are_not_spelled_with_an_underscore_label() {
    let result = parse_program_la("functio f(iuncta<_: f32> pair) → vacuum {}");
    assert!(!result.success());
    assert!(
        result
            .errors
            .iter()
            .any(|error| error.kind == ParseErrorKind::Expected)
    );
}

#[test]
fn labeled_tuple_arity_cap_counts_labeled_elements() {
    let args = (0..16)
        .map(|index| format!("e{index}: u8"))
        .collect::<Vec<_>>()
        .join(", ");
    let accepted = parse_ok_la(&format!("functio f(iuncta<{args}> many) → vacuum {{}}"));
    let program = accepted.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Named(_, params) = &func.params[0].ty.kind else {
        panic!("expected iuncta type");
    };
    assert_eq!(params.len(), 16);

    let args = (0..17)
        .map(|index| format!("e{index}: u8"))
        .collect::<Vec<_>>()
        .join(", ");
    let rejected = parse_program_la(&format!("functio f(iuncta<{args}> many) → vacuum {{}}"));
    assert!(rejected.errors.iter().any(|error| {
        error.kind == ParseErrorKind::TypeInvalid
            && error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::TupleArityExceeded)
    }));
}

#[test]
fn parses_promissum_failable_type_with_exit_arrow_channel() {
    let result = parse_ok_la("functio f(fiet<signatus ⇥ textus> future) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::PromiseFailable(success, alternate) = &func.params[0].ty.kind else {
        panic!("expected failable promissum type");
    };
    let TypeExprKind::Named(success, _) = &success.kind else {
        panic!("expected success type");
    };
    assert_eq!(result.interner.resolve(success.name), "signatus");
    let TypeExprKind::Named(alternate, _) = &alternate.kind else {
        panic!("expected alternate type");
    };
    assert_eq!(result.interner.resolve(alternate.name), "textus");
}

#[test]
fn rejects_promissum_comma_alternate_type() {
    parse_errors_include_issue(
        "functio f(fiet<signatus, textus> future) → vacuum {}",
        ParseErrorKind::TypeInvalid,
        radix_diagnostics::DiagnosticId::PromiseAlternateUsesExitArrow,
    );
}

#[test]
fn parses_tuple_type_with_sixteen_elements() {
    // 16 elements — maximum allowed
    let source = "functio f(iuncta<u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8> many) → vacuum {}";
    let result = parse_ok_la(source);
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Named(name, params) = &func.params[0].ty.kind else {
        panic!("expected iuncta type");
    };
    assert_eq!(result.interner.resolve(name.name), "iuncta");
    assert_eq!(params.len(), 16);
}

#[test]
fn rejects_tuple_with_seventeen_elements() {
    parse_errors_include_issue(
        "incipit { sit iuncta<u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8> big ← vacua }",
        ParseErrorKind::TypeInvalid,
        radix_diagnostics::DiagnosticId::TupleArityExceeded,
    );
}

#[test]
fn parses_tuple_with_single_element() {
    let result = parse_ok_la("functio f(iuncta<textus> single) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Named(name, params) = &func.params[0].ty.kind else {
        panic!("expected iuncta type");
    };
    assert_eq!(result.interner.resolve(name.name), "iuncta");
    assert_eq!(params.len(), 1);
}

#[test]
fn parses_tuple_with_nested_types() {
    let result =
        parse_ok_la("functio f(iuncta<lista<textus>, iuncta<signatus, f32>> nested) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Named(name, params) = &func.params[0].ty.kind else {
        panic!("expected iuncta type");
    };
    assert_eq!(result.interner.resolve(name.name), "iuncta");
    assert_eq!(params.len(), 2);
    // First param: list<text>
    let TypeExprKind::Named(list, lista_params) = &generic_arg_type(&params[0]).kind else {
        panic!("expected lista type");
    };
    assert_eq!(result.interner.resolve(list.name), "lista");
    assert_eq!(lista_params.len(), 1);
    // Second param: iuncta<number, f32>
    let TypeExprKind::Named(inner_iuncta, inner_params) = &generic_arg_type(&params[1]).kind else {
        panic!("expected inner iuncta type");
    };
    assert_eq!(result.interner.resolve(inner_iuncta.name), "iuncta");
    assert_eq!(inner_params.len(), 2);
}

#[test]
fn parses_ratio_type_with_mandatory_labels_and_holes() {
    let result = parse_ok_la("functio f(ratio<g: f32, w: _, fixum: fractus> value) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Named(name, params) = &func.params[0].ty.kind else {
        panic!("expected ratio type");
    };
    assert_eq!(result.interner.resolve(name.name), "ratio");
    assert_eq!(params.len(), 3);
    assert!(matches!(
        generic_arg_type(&params[0]).kind,
        TypeExprKind::Named(_, _)
    ));
    assert!(matches!(
        generic_arg_type(&params[1]).kind,
        TypeExprKind::Infer
    ));
    assert!(matches!(
        generic_arg_type(&params[2]).kind,
        TypeExprKind::Named(_, _)
    ));
    let labels = params
        .iter()
        .map(|param| {
            generic_arg_type(param)
                .iuncta_label
                .as_ref()
                .map(|label| result.interner.resolve(label.name))
        })
        .collect::<Vec<_>>();
    assert_eq!(labels, vec![Some("g"), Some("w"), Some("fixum")]);
}

#[test]
fn parses_ratio_as_an_ordinary_binding_name() {
    let _ = parse_ok_la("sit signatus ratio ← 3\nfunctio f(f32 ratio) → vacuum {}");
}

#[test]
fn rejects_unlabeled_ratio_type_argument_with_targeted_issue() {
    expect_expected_issue(
        "functio f(ratio<f32, w: signatus> value) → vacuum {}",
        radix_diagnostics::DiagnosticId::RatioTypeArgLabelRequired,
    );
}

#[test]
fn record_field_list_hole_parses_as_hole_type() {
    let result = parse_ok_la("functio f(ratio<*> v) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    assert!(matches!(
        func.params[0].ty.kind,
        TypeExprKind::FieldListHole
    ));
}

#[test]
fn record_field_list_hole_must_be_sole_argument() {
    expect_expected_issue(
        "functio f(ratio<g: f32, *> value) → vacuum {}",
        radix_diagnostics::DiagnosticId::RatioFieldListHoleNotSole,
    );
    expect_expected_issue(
        "functio f(ratio<*, g: f32> value) → vacuum {}",
        radix_diagnostics::DiagnosticId::RatioFieldListHoleNotSole,
    );
}

#[test]
fn record_underscore_argument_still_requires_label() {
    expect_expected_issue(
        "functio f(ratio<_> value) → vacuum {}",
        radix_diagnostics::DiagnosticId::RatioTypeArgLabelRequired,
    );
}

#[test]
fn rejects_duplicate_ratio_labels_at_the_duplicate_label() {
    let source = "functio f(ratio<g: f32, g: signatus> value) → vacuum {}";
    let result = parse_program_la(source);
    let error = result
        .errors
        .iter()
        .find(|error| {
            error.kind == ParseErrorKind::Expected
                && error.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::DuplicateTupleElementLabel)
        })
        .expect("duplicate label diagnostic");
    let duplicate_label_start =
        u32::try_from(source.rfind("g:").expect("duplicate label")).expect("offset fits u32");
    assert_eq!(error.span.start, duplicate_label_start);
    assert_eq!(error.span.end, duplicate_label_start + 1);
}

#[test]
fn rejects_trailing_comma_in_ratio_type_arguments() {
    parse_errors_include_issue(
        "functio f(ratio<g: f32,> value) → vacuum {}",
        ParseErrorKind::Expected,
        radix_diagnostics::DiagnosticId::ItemListTrailingComma,
    );
}

// =============================================================================
// union hole type (`∪`)
// =============================================================================

#[test]
fn parses_union_hole_binding_type() {
    let result = parse_ok_la("sit ∪ x ← 1");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Var(decl) = &program.statements[0].kind else {
        panic!("expected variable declaration");
    };
    let ty = decl.ty.as_ref().expect("explicit type slot");
    assert!(matches!(ty.kind, TypeExprKind::UnionHole));
}

#[test]
fn parses_union_hole_param_type() {
    let result = parse_ok_la("functio f(∪ value) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    assert!(matches!(func.params[0].ty.kind, TypeExprKind::UnionHole));
}

#[test]
fn parses_union_hole_list_element() {
    let result = parse_ok_la("functio f(lista<∪> values) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Named(name, params) = &func.params[0].ty.kind else {
        panic!("expected lista type");
    };
    assert_eq!(result.interner.resolve(name.name), "lista");
    assert_eq!(params.len(), 1);
    assert!(matches!(
        generic_arg_type(&params[0]).kind,
        TypeExprKind::UnionHole
    ));
}

#[test]
fn parses_union_hole_return_type() {
    let result = parse_ok_la("functio f() → ∪ { redde 1 }");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let ret = func.ret.as_ref().expect("return type");
    assert!(matches!(ret.kind, TypeExprKind::UnionHole));
}

#[test]
fn parses_union_hole_function_parameter_slot() {
    // `(∪)` as a parameter slot inside a function-type annotation.
    let result = parse_ok_la("functio f((∪) → signatus cb) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Func(sig) = &func.params[0].ty.kind else {
        panic!("expected function type");
    };
    assert_eq!(sig.params.len(), 1);
    assert!(matches!(sig.params[0].kind, TypeExprKind::UnionHole));
}

#[test]
fn parses_union_hole_genus_field() {
    let result = parse_ok_la("genus Panel { varia ∪ body }");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Class(class) = &program.statements[0].kind else {
        panic!("expected genus");
    };
    let ClassMemberKind::Field(field) = &class.members[0].kind else {
        panic!("expected field");
    };
    assert!(matches!(field.ty.kind, TypeExprKind::UnionHole));
    assert_eq!(result.interner.resolve(field.name.name), "body");
}

#[test]
fn parses_union_hole_tabula_value_slot() {
    let result = parse_ok_la("functio f(tabula<textus, ∪> m) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Named(name, params) = &func.params[0].ty.kind else {
        panic!("expected tabula type");
    };
    assert_eq!(result.interner.resolve(name.name), "tabula");
    assert_eq!(params.len(), 2);
    assert!(matches!(
        generic_arg_type(&params[1]).kind,
        TypeExprKind::UnionHole
    ));
}

#[test]
fn rejects_cup_after_union_hole() {
    // `A ∪ ∪`: the right-hand member slot is itself a union hole.
    parse_errors_include_issue(
        "functio f(A ∪ ∪ value) → vacuum {}",
        ParseErrorKind::TypeInvalid,
        radix_diagnostics::DiagnosticId::UnexpectedCupAfterUnionHole,
    );
    // `A ∪ ∪ B`: same, with a member following the stray cup.
    parse_errors_include_issue(
        "functio f(A ∪ ∪ B value) → vacuum {}",
        ParseErrorKind::TypeInvalid,
        radix_diagnostics::DiagnosticId::UnexpectedCupAfterUnionHole,
    );
    // `∪ ∪`: a hole directly followed by a cup.
    parse_errors_include_issue(
        "functio f(∪ ∪ value) → vacuum {}",
        ParseErrorKind::TypeInvalid,
        radix_diagnostics::DiagnosticId::UnexpectedCupAfterUnionHole,
    );
}

#[test]
fn rejects_union_hole_as_missing_binary_side() {
    // A leading `∪` is always the hole form; it can never be a binary cup
    // operator with a missing left side (`∪ B`). The hole consumes the whole
    // type expression, so the stray `B` is a structured parse error at the
    // enclosing grammar site.
    let result = parse_program_la("functio f(∪ B value) → vacuum {}");
    assert!(
        result
            .errors
            .iter()
            .any(|err| err.kind == ParseErrorKind::Expected),
        "expected a structured parse error for `∪ B`, got {:?}",
        result
            .errors
            .iter()
            .map(|err| (err.kind, err.args.clone()))
            .collect::<Vec<_>>()
    );
}

#[test]
fn union_hole_keeps_infer_and_binary_union_unchanged() {
    // `_` still parses as the monomorphic hole and may appear as a union member.
    let result = parse_ok_la("functio f(_ ∪ textus value) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Union(members) = &func.params[0].ty.kind else {
        panic!("expected union type");
    };
    assert_eq!(members.len(), 2);
    assert!(matches!(members[0].kind, TypeExprKind::Infer));
    assert!(
        matches!(&members[1].kind, TypeExprKind::Named(n, _) if result.interner.resolve(n.name) == "textus")
    );

    // `A ∪ B` explicit unions keep their meaning.
    let result = parse_ok_la("functio f(signatus ∪ textus value) → vacuum {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    let TypeExprKind::Union(members) = &func.params[0].ty.kind else {
        panic!("expected union type");
    };
    assert_eq!(members.len(), 2);
    assert!(
        matches!(&members[0].kind, TypeExprKind::Named(n, _) if result.interner.resolve(n.name) == "signatus")
    );
    assert!(
        matches!(&members[1].kind, TypeExprKind::Named(n, _) if result.interner.resolve(n.name) == "textus")
    );
}

// ── U0: type-level `∩` (Cap) grammar ─────────────────────────────────────────

#[test]
fn parses_intersection_chain_and_flattens() {
    let result = parse_ok_la("typus All = A ∩ B ∩ C");
    let program = result.program.as_ref().expect("program");
    let StmtKind::TypeAlias(alias) = &program.statements[0].kind else {
        panic!("expected type alias");
    };
    let TypeExprKind::Intersection(members) = &alias.ty.kind else {
        panic!("expected intersection type, got {:?}", alias.ty.kind);
    };
    assert_eq!(members.len(), 3);
    for expected in ["A", "B", "C"] {
        assert!(
            members
                .iter()
                .any(|m| matches!(&m.kind, TypeExprKind::Named(n, _)
                if result.interner.resolve(n.name) == expected)),
            "missing member {expected}"
        );
    }
}

#[test]
fn intersection_binds_tighter_than_union() {
    let result = parse_ok_la("typus Mixed = A ∩ B ∪ C");
    let program = result.program.as_ref().expect("program");
    let StmtKind::TypeAlias(alias) = &program.statements[0].kind else {
        panic!("expected type alias");
    };
    let TypeExprKind::Union(members) = &alias.ty.kind else {
        panic!("expected union at the top level, got {:?}", alias.ty.kind);
    };
    assert_eq!(members.len(), 2);
    assert!(
        matches!(&members[0].kind, TypeExprKind::Intersection(inner) if inner.len() == 2),
        "first union member must be the A ∩ B intersection"
    );
    assert!(
        matches!(&members[1].kind, TypeExprKind::Named(n, _) if result.interner.resolve(n.name) == "C")
    );
}

#[test]
fn implements_clause_accepts_cap_separator() {
    let result = parse_ok_la("genus Doc implet Readable ∩ Seekable {}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Class(class) = &program.statements[0].kind else {
        panic!("expected class");
    };
    assert_eq!(class.implements.len(), 2);
    assert_eq!(
        result.interner.resolve(class.implements[0].name.name),
        "Readable"
    );
    assert_eq!(
        result.interner.resolve(class.implements[1].name.name),
        "Seekable"
    );
}

#[test]
fn implements_clause_rejects_union_separator() {
    // R1: `∪` is not an implements item separator — disjunctive conformance is
    // not parseable, so it fails closed.
    let result = parse_program_la("genus Doc implet Readable ∪ Seekable {}");
    assert!(!result.errors.is_empty(), "implements-∪ must not parse");
}

#[test]
fn implements_clause_rejects_hole() {
    let result = parse_program_la("genus Doc implet _ {}");
    assert!(!result.errors.is_empty(), "implements hole must not parse");
}

// --- authored type-form levels (ATF-1) ---

use radix_syntax::{TypeExpr, TypeFormLevel};

fn binding_annotation(source: &str) -> TypeExpr {
    let result = parse_ok_la(source);
    let program = result
        .program
        .as_ref()
        .expect("parser should produce a program");
    let StmtKind::Var(decl) = &program.statements[0].kind else {
        panic!("expected var binding, got {:?}", program.statements[0].kind);
    };
    decl.ty.clone().expect("binding should carry an annotation")
}

fn first_type_arg(expr: &TypeExpr) -> TypeExpr {
    let TypeExprKind::Named(_, args) = &expr.kind else {
        panic!("expected named type, got {:?}", expr.kind);
    };
    let GenericArgExpr::Type(child) = &args[0] else {
        panic!("expected type argument, got {:?}", args[0]);
    };
    child.clone()
}

fn first_tensor_element(expr: &TypeExpr) -> TypeExpr {
    let TypeExprKind::Tensor(elem, _) = &expr.kind else {
        panic!("expected tensor type, got {:?}", expr.kind);
    };
    (**elem).clone()
}

#[test]
fn type_form_levels_capture_sugar_roots_and_width_children() {
    // Long root keeps L0; its bare-width element is authored SHORT.
    let long_list = binding_annotation("sit lista<u32> xs ← vacua");
    assert_eq!(long_list.form, TypeFormLevel::LONG);
    assert_eq!(first_type_arg(&long_list).form, TypeFormLevel::SHORT);

    // Fused list sugar: root SHORT, bare-width element SHORT.
    let fused_list = binding_annotation("sit lu32 xs ← vacua");
    assert_eq!(fused_list.form, TypeFormLevel::SHORT);
    assert_eq!(first_type_arg(&fused_list).form, TypeFormLevel::SHORT);

    // Long tensor keeps L0; bare-width element SHORT.
    let long_tensor = binding_annotation("sit tensor<f32, [2, 2]> t ← vacua");
    assert_eq!(long_tensor.form, TypeFormLevel::LONG);
    assert_eq!(
        first_tensor_element(&long_tensor).form,
        TypeFormLevel::SHORT
    );

    // Fused tensor sugar: root SHORT, element SHORT.
    let fused_tensor = binding_annotation("sit tf32[2, 2] t ← vacua");
    assert_eq!(fused_tensor.form, TypeFormLevel::SHORT);
    assert_eq!(
        first_tensor_element(&fused_tensor).form,
        TypeFormLevel::SHORT
    );

    // Bare width marker is itself SHORT.
    let bare_width = binding_annotation("sit u32 x ← 1");
    assert_eq!(bare_width.form, TypeFormLevel::SHORT);

    // Long collection head over a width marker: root LONG, width argument SHORT.
    let long_scalar = binding_annotation("sit lista<u32> x ← vacua");
    assert_eq!(long_scalar.form, TypeFormLevel::LONG);
    assert_eq!(first_type_arg(&long_scalar).form, TypeFormLevel::SHORT);
}

#[test]
fn type_form_levels_stay_independent_under_nesting() {
    // `list<list<u32>>`: both collection roots LONG, inner bare width SHORT.
    let nested = binding_annotation("sit lista<lista<u32>> xs ← vacua");
    assert_eq!(nested.form, TypeFormLevel::LONG);
    let mid = first_type_arg(&nested);
    assert_eq!(mid.form, TypeFormLevel::LONG);
    assert_eq!(first_type_arg(&mid).form, TypeFormLevel::SHORT);

    // Fused sugar does not propagate SHORT to ancestors: `list<lu32>` keeps
    // the outer root LONG with a SHORT fused-list child.
    let fused_child = binding_annotation("sit lista<lu32> xs ← vacua");
    assert_eq!(fused_child.form, TypeFormLevel::LONG);
    let child = first_type_arg(&fused_child);
    assert_eq!(child.form, TypeFormLevel::SHORT);
    assert_eq!(first_type_arg(&child).form, TypeFormLevel::SHORT);
}

struct ParamIntPack {
    english: bool,
}
impl radix_lexer::KeywordPack for ParamIntPack {
    fn pack_id(&self) -> &'static str {
        if self.english { "en" } else { "la" }
    }
    fn keyword_token_kind(&self, _: &str) -> Option<radix_lexer::TokenKind> {
        None
    }
    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        if self.english && text == "fn" {
            Some("functio")
        } else {
            None
        }
    }
    fn type_latin_key(&self, text: &str) -> Option<&str> {
        match (self.english, text) {
            (true, "signed") | (false, "signatus") => Some("signatus"),
            (true, "unsigned") | (false, "insignatus") => Some("insignatus"),
            _ => None,
        }
    }
    fn type_surfaces(&self) -> Vec<(String, String)> {
        [
            ("signatus", if self.english { "signed" } else { "signatus" }),
            (
                "insignatus",
                if self.english {
                    "unsigned"
                } else {
                    "insignatus"
                },
            ),
        ]
        .into_iter()
        .map(|(a, b)| (a.into(), b.into()))
        .collect()
    }
    fn keyword_suggestion(&self, _: &str) -> Option<String> {
        None
    }
}

#[test]
fn param_int_accepts_width_and_bare_heads() {
    for (english, source) in [
        (
            false,
            "functio f(signatus[8] a, insignatus[N] b, signatus c, insignatus d) {}",
        ),
        (
            true,
            "fn f(signed[8] a, unsigned[N] b, signed c, unsigned d) {} ",
        ),
    ] {
        let result = crate::parse(radix_lexer::lex_with_locale_pack(
            source,
            &ParamIntPack { english },
        ));
        assert!(result.success(), "{:?}", result.errors);
        let StmtKind::Func(f) = &result.program.as_ref().unwrap().statements[0].kind else {
            panic!()
        };
        assert!(
            matches!(&f.params[0].ty.kind, TypeExprKind::ParamInt { signed: true, width } if matches!(**width, ShapeExpr::Literal(8)))
        );
        assert!(
            matches!(&f.params[1].ty.kind, TypeExprKind::ParamInt { signed: false, width } if matches!(**width, ShapeExpr::Var(_)))
        );
        let expected_heads = if english {
            [
                ("signed", radix_syntax::SyntaxBuiltinTypeHead::Signed),
                ("unsigned", radix_syntax::SyntaxBuiltinTypeHead::Unsigned),
            ]
        } else {
            [
                ("signatus", radix_syntax::SyntaxBuiltinTypeHead::Signed),
                ("insignatus", radix_syntax::SyntaxBuiltinTypeHead::Unsigned),
            ]
        };
        for (param, (expected_name, expected_head)) in f.params[2..].iter().zip(expected_heads) {
            assert!(
                matches!(&param.ty.kind, TypeExprKind::Named(name, args) if result.interner.resolve(name.name) == expected_name && args.is_empty())
            );
            assert_eq!(param.ty.builtin_head, Some(expected_head));
        }
    }
}

#[test]
fn param_int_wrong_arity_has_issue_and_count() {
    for (suffix, count) in [("[]", "0"), ("[1, 2]", "2"), ("[1, 2, 3, 4, 5]", "5")] {
        for head in ["signatus", "insignatus"] {
            let result = parse_program_la(&format!("functio f({head}{suffix} x) {{}}"));
            let error = result
                .errors
                .iter()
                .find(|e| {
                    e.kind == ParseErrorKind::TypeInvalid
                        && e.diagnostic_id == Some(radix_diagnostics::DiagnosticId::ParamIntArity)
                })
                .expect("arity diagnostic");
            assert!(
                error
                    .args
                    .iter()
                    .any(|a| a.name == "count" && a.value == count),
                "{:?}",
                error.args
            );
        }
    }
}

#[test]
fn builtin_type_heads_cross_parser_wall_with_typed_identity() {
    use radix_syntax::SyntaxBuiltinTypeHead;

    let int_ty = binding_annotation("sit signatus x ← 1");
    assert_eq!(int_ty.builtin_head, Some(SyntaxBuiltinTypeHead::Signed));

    let list_ty = binding_annotation("sit lista<textus> xs ← vacua");
    assert_eq!(list_ty.builtin_head, Some(SyntaxBuiltinTypeHead::List));
    assert_eq!(
        first_type_arg(&list_ty).builtin_head,
        Some(SyntaxBuiltinTypeHead::Text)
    );

    let user_ty = binding_annotation("sit UserRecord r ← x");
    assert_eq!(user_ty.builtin_head, None);
    assert!(matches!(&user_ty.kind, TypeExprKind::Named(_, args) if args.is_empty()));
}

#[test]
fn braced_and_statement_annotations_carry_typed_family_and_field_keys() {
    use radix_syntax::{AnnotationFamily, AnnotationFieldKey, AnnotationKind};

    let result = parse_ok_la(
        "@ optio { typus = textus, brevis = \"v\" }\n\
         @ custom { foo = 1 }\n\
         @ commune\n\
         functio f() {}\n",
    );
    let program = result.program.as_ref().expect("program");
    let annotations = &program.statements[0].annotations;
    assert_eq!(annotations.len(), 3);

    let AnnotationKind::Braced(optio) = &annotations[0].kind else {
        panic!("expected braced optio, got {:?}", annotations[0].kind);
    };
    assert_eq!(optio.family, Some(AnnotationFamily::Option));
    assert_eq!(optio.fields[0].key, Some(AnnotationFieldKey::Type));
    assert_eq!(optio.fields[1].key, Some(AnnotationFieldKey::Short));

    let AnnotationKind::Braced(custom) = &annotations[1].kind else {
        panic!("expected braced custom, got {:?}", annotations[1].kind);
    };
    assert_eq!(custom.family, None);
    assert_eq!(custom.fields[0].key, None);

    let AnnotationKind::Statement(commune) = &annotations[2].kind else {
        panic!("expected statement commune, got {:?}", annotations[2].kind);
    };
    assert_eq!(commune.family, Some(AnnotationFamily::Shared));
}

#[test]
fn bounded_text_and_ascii_bracket_syntax_parses_in_en_and_la() {
    use radix_syntax::{ExprKind, SyntaxBuiltinTypeHead};

    struct TextBracketPack {
        english: bool,
    }
    impl radix_lexer::KeywordPack for TextBracketPack {
        fn pack_id(&self) -> &'static str {
            if self.english { "en" } else { "la" }
        }
        fn keyword_token_kind(&self, _: &str) -> Option<radix_lexer::TokenKind> {
            None
        }
        fn keyword_latin_key(&self, text: &str) -> Option<&str> {
            match (self.english, text) {
                (true, "fn") | (false, "functio") => Some("functio"),
                (true, "let") | (false, "sit") => Some("sit"),
                (true, "return") | (false, "redde") => Some("redde"),
                (true, "size") | (false, "magnitudo") => Some("magnitudo"),
                (_, "via") => Some("via"),
                _ => None,
            }
        }
        fn type_latin_key(&self, text: &str) -> Option<&str> {
            match (self.english, text) {
                (true, "string") | (false, "textus") => Some("textus"),
                (_, "ascii") => Some("ascii"),
                (true, "signed") | (false, "signatus") => Some("signatus"),
                _ => None,
            }
        }
        fn type_surfaces(&self) -> Vec<(String, String)> {
            [
                ("textus", if self.english { "string" } else { "textus" }),
                ("ascii", "ascii"),
                ("signatus", if self.english { "signed" } else { "signatus" }),
            ]
            .into_iter()
            .map(|(a, b)| (a.into(), b.into()))
            .collect()
        }
        fn keyword_suggestion(&self, _: &str) -> Option<String> {
            None
        }
    }

    for (english, source) in [
        (
            true,
            "fn f<size N>(string[8] a, string[_] b, string[N + 1] c, ascii[16] d, ascii[_] e) → string[8] {\n\
                 let string[8] s ← \"ab\" ↦ string[8]\n\
                 let ascii[4] h ← 255 ↦ ascii[4] via hex\n\
                 let _ idx ← s[0]\n\
                 return s\n\
             }",
        ),
        (
            false,
            "functio f<magnitudo N>(textus[8] a, textus[_] b, textus[N + 1] c, ascii[16] d, ascii[_] e) → textus[8] {\n\
                 sit textus[8] s ← \"ab\" ↦ textus[8]\n\
                 sit ascii[4] h ← 255 ↦ ascii[4] via hex\n\
                 sit _ idx ← s[0]\n\
                 redde s\n\
             }",
        ),
    ] {
        let result = crate::parse(radix_lexer::lex_with_locale_pack(
            source,
            &TextBracketPack { english },
        ));
        assert!(result.success(), "{:?}", result.errors);
        let StmtKind::Func(f) = &result.program.as_ref().unwrap().statements[0].kind else {
            panic!("expected function");
        };
        assert_eq!(
            f.params[0].ty.builtin_head,
            Some(SyntaxBuiltinTypeHead::Text)
        );
        assert!(matches!(
            &f.params[0].ty.kind,
            TypeExprKind::Named(_, args)
                if matches!(args.as_slice(), [GenericArgExpr::Size(ShapeExpr::Tuple(dims))]
                    if matches!(dims.as_slice(), [ShapeExpr::Literal(8)]))
        ));
        assert!(matches!(
            &f.params[1].ty.kind,
            TypeExprKind::Named(_, args)
                if matches!(args.as_slice(), [GenericArgExpr::Size(ShapeExpr::Tuple(dims))]
                    if matches!(dims.as_slice(), [ShapeExpr::Infer]))
        ));
        assert!(matches!(
            &f.params[2].ty.kind,
            TypeExprKind::Named(_, args)
                if matches!(args.as_slice(), [GenericArgExpr::Size(ShapeExpr::Tuple(dims))]
                    if matches!(dims.as_slice(), [ShapeExpr::Add(_, 1)]))
        ));
        assert_eq!(
            f.params[3].ty.builtin_head,
            Some(SyntaxBuiltinTypeHead::Ascii)
        );
        assert!(matches!(
            &f.params[4].ty.kind,
            TypeExprKind::Named(_, args)
                if matches!(args.as_slice(), [GenericArgExpr::Size(ShapeExpr::Tuple(dims))]
                    if matches!(dims.as_slice(), [ShapeExpr::Infer]))
        ));
        let body = f.body.as_ref().expect("body");
        let StmtKind::Var(binding) = &body.statements[0].kind else {
            panic!("expected binding");
        };
        assert!(matches!(
            binding.init.as_deref().map(|e| &e.kind),
            Some(ExprKind::Conversion(_))
        ));
        let StmtKind::Var(index_binding) = &body.statements[2].kind else {
            panic!("expected index binding");
        };
        assert!(matches!(
            index_binding.init.as_deref().map(|e| &e.kind),
            Some(ExprKind::Index(_))
        ));
    }
}

#[test]
fn bracketed_container_capacities_and_list_ranges_parse() {
    let result = parse_ok_la(
        "functio f<magnitudo N>(\n\
             lista<signatus, [8]> a,\n\
             lista<signatus, [_]> b,\n\
             lista<signatus, [N + 1]> c,\n\
             lista<signatus, [1 … 8]> d,\n\
             lista<signatus, [1 ‥ 8]> e,\n\
             lista<signatus, [1 … ∞]> g,\n\
             vector<f32, [4]> h,\n\
             vector<f32, [_]> i,\n\
             queue<signatus, [8]> j,\n\
             queue<signatus, [_]> k,\n\
             stack<signatus, [8]> l,\n\
             stack<signatus, [_]> m\n\
         ) → vacuum {}",
    );
    let StmtKind::Func(f) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected functio");
    };
    assert!(matches!(
        &f.params[3].ty.kind,
        TypeExprKind::Named(_, args)
            if matches!(args.as_slice(), [_, GenericArgExpr::Range(r)]
                if r.sized && matches!(r.kind, radix_syntax::RangeKind::Inclusive))
    ));
    assert!(matches!(
        &f.params[4].ty.kind,
        TypeExprKind::Named(_, args)
            if matches!(args.as_slice(), [_, GenericArgExpr::Range(r)]
                if r.sized && matches!(r.kind, radix_syntax::RangeKind::Exclusive))
    ));
    assert!(matches!(
        &f.params[6].ty.kind,
        TypeExprKind::Vector(_, ShapeExpr::Tuple(dims))
            if matches!(dims.as_slice(), [ShapeExpr::Literal(4)])
    ));
    assert!(matches!(
        &f.params[7].ty.kind,
        TypeExprKind::Vector(_, ShapeExpr::Tuple(dims))
            if matches!(dims.as_slice(), [ShapeExpr::Infer])
    ));

    // Range syntax inside `[...]` is admitted for `list` and `tensor`, not for
    // fixed-capacity `textus`, `ascii`, `vector`, `queue`, or `stack`.
    for rejected in [
        "functio f(textus[1 … 8] s) {}",
        "functio f(ascii[1 … 8] s) {}",
        "functio f(vector<f32, [1 … 4]> v) {}",
        "functio f(queue<signatus, [1 … 8]> q) {}",
        "functio f(stack<signatus, [1 … 8]> s) {}",
    ] {
        let parsed = parse_program_la(rejected);
        assert!(
            parsed.errors.iter().any(|err| err.args.iter().any(|arg| {
                arg.name == "issue" && arg.value == "figura_range_requires_tensor_shape"
            })),
            "expected figura_range_requires_tensor_shape for `{rejected}`, got {:?}",
            parsed.errors
        );
    }
}

#[test]
fn parses_parameterized_bits_widths_and_symbolic_sums() {
    let result = parse_ok_la(
        "functio f<magnitudo S, magnitudo E, magnitudo M>(bits[1] a, bits[4] b, bits[64] c, bits[S + E + M] d) → bits[1 + E + M] {}",
    );
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function");
    };
    assert!(matches!(
        &func.params[0].ty.kind,
        TypeExprKind::ParamBits { width } if matches!(width.as_ref(), ShapeExpr::Literal(1))
    ));
    assert!(matches!(
        &func.params[1].ty.kind,
        TypeExprKind::ParamBits { width } if matches!(width.as_ref(), ShapeExpr::Literal(4))
    ));
    assert!(matches!(
        &func.params[2].ty.kind,
        TypeExprKind::ParamBits { width } if matches!(width.as_ref(), ShapeExpr::Literal(64))
    ));
    assert!(matches!(
        &func.params[3].ty.kind,
        TypeExprKind::ParamBits { width } if matches!(width.as_ref(), ShapeExpr::AddExpr(_, _))
    ));
    let ret = func.ret.as_ref().expect("return type");
    assert!(matches!(
        &ret.kind,
        TypeExprKind::ParamBits { width } if matches!(width.as_ref(), ShapeExpr::AddExpr(_, _))
    ));

    // Bare `bits` in type position records builtin head `Bits` for semantic refusal;
    // value-position `bits` local bindings and indexing stay unaffected.
    let bare = parse_ok_la("functio g(bits x) → vacuum {}");
    let StmtKind::Func(g) = &bare.program.as_ref().expect("program").statements[0].kind else {
        panic!("expected function");
    };
    assert_eq!(
        g.params[0].ty.builtin_head,
        Some(radix_syntax::SyntaxBuiltinTypeHead::Bits)
    );
    let _ =
        parse_ok_la("incipit { sit b8 bits ← 0xf0\n sit lista<b8> arr ← [bits]\n nota arr[0] }");

    // Empty or multi-argument `bits[...]` emits `ParamBitsArity`.
    for bad in [
        "functio h(bits[] x) → vacuum {}",
        "functio h(bits[4, 8] x) → vacuum {}",
    ] {
        let parsed = parse_program_la(bad);
        assert!(
            parsed
                .errors
                .iter()
                .any(|err| err.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::ParamBitsArity)),
            "expected ParamBitsArity for `{bad}`, got {:?}",
            parsed.errors
        );
    }
}

#[test]
fn parameterized_numeric_arity_reports_full_count() {
    use radix_diagnostics::DiagnosticId;
    for (ty, id, count) in [
        ("fractus[]", DiagnosticId::ParamFloatArity, "0"),
        ("fractus[1]", DiagnosticId::ParamFloatArity, "1"),
        ("fractus[1, 2, 3, 4, 5]", DiagnosticId::ParamFloatArity, "5"),
        ("decimalis[]", DiagnosticId::ParamDecimalArity, "0"),
        (
            "decimalis[1, 2, 3, 4]",
            DiagnosticId::ParamDecimalArity,
            "4",
        ),
    ] {
        let source = format!("functio f({ty} x) → vacuum {{}}");
        let result = parse_program_la(&source);
        let err = result
            .errors
            .iter()
            .find(|err| err.diagnostic_id == Some(id))
            .unwrap_or_else(|| panic!("missing {id:?}: {:?}", result.errors));
        assert!(
            err.args
                .iter()
                .any(|arg| arg.name == "count" && arg.value == count),
            "{:?}",
            err.args
        );
    }
    for ty in [
        "fractus[4, 3]",
        "fractus[0, 8, 0]",
        "decimalis[2]",
        "decimalis[32, 2]",
    ] {
        let _ = parse_ok_la(&format!("functio f({ty} x) → vacuum {{}}"));
    }
}

#[test]
fn parses_stream_carrier_with_optional_alternate() {
    let parsed = parse_ok_la(
        "functio f(flumen<signatus> a, flumen<flumen<signatus> ⇥ textus> b) → vacuum {}",
    );
    let StmtKind::Func(func) = &parsed.program.as_ref().expect("program").statements[0].kind else {
        panic!("expected function");
    };
    assert!(matches!(
        &func.params[0].ty.kind,
        TypeExprKind::AsyncCursor(_, None)
    ));
    let TypeExprKind::AsyncCursor(item, Some(_)) = &func.params[1].ty.kind else {
        panic!("expected failable stream");
    };
    assert!(matches!(&item.kind, TypeExprKind::AsyncCursor(_, None)));
    let missing_argument = parse_program_la("functio f(flumen x) → vacuum {}");
    assert!(!missing_argument.success());
    let missing_close = parse_program_la("functio f(flumen<signatus x) → vacuum {}");
    assert!(!missing_close.success());
}

#[test]
fn parses_async_and_generator_carrier_keywords() {
    let parsed = parse_ok_la(
        "functio f(fiet<fiunt<signatus>> a, fiunt<fiet<signatus>> b, fiet<signatus ⇥ textus> c) → vacuum {}",
    );
    let StmtKind::Func(func) = &parsed.program.as_ref().expect("program").statements[0].kind else {
        panic!("expected function");
    };
    assert!(matches!(func.params[0].ty.kind, TypeExprKind::Named(_, _)));
    assert!(matches!(func.params[1].ty.kind, TypeExprKind::Named(_, _)));
    assert!(matches!(
        func.params[2].ty.kind,
        TypeExprKind::PromiseFailable(_, _)
    ));
    assert!(!parse_program_la("functio f(fiet<signatus ⇥> x) → vacuum {}").success());

    let patterns = parse_ok_la(
        "discerne x { casu fiet<signatus> ergo tacet casu fiunt<signatus> ergo tacet casu flumen<signatus> ergo tacet }",
    );
    let StmtKind::Match(stmt) = &patterns.program.as_ref().expect("program").statements[0].kind
    else {
        panic!("expected match");
    };
    for arm in &stmt.arms {
        assert!(matches!(arm.patterns[0], radix_syntax::Pattern::Type(_, _)));
    }
}
