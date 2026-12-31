use super::*;
use crate::{GenericParamDescriptor, GenericParamSort, TypeParamConstraint};
use radix_lexer::Symbol;
use radix_target::Target;

// F-009: common_type must preserve optionality when one branch is Option<T>
// and the other is T or nihil.
#[test]
fn common_type_preserves_optionality_on_join() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);

    let number = checker.number_type();
    let opt_number = checker.types.option(number);
    let nihil = checker.types.primitive(Primitive::None);
    let vacuous_span = radix_lexer::Span::default();

    // Option<T> + T → Option<T> (not T)
    let joined = checker.common_type(opt_number, number, vacuous_span);
    let resolved = checker.resolve_inferred_type(joined);
    assert!(
        matches!(checker.types.get(resolved), Type::Option(inner) if *inner == number),
        "F-009: common_type(Option<Numerus>, Numerus) must return Option<Numerus>, got {:?}",
        checker.types.get(resolved),
    );

    // T + Option<T> → Option<T>
    let joined = checker.common_type(number, opt_number, vacuous_span);
    let resolved = checker.resolve_inferred_type(joined);
    assert!(
        matches!(checker.types.get(resolved), Type::Option(inner) if *inner == number),
        "F-009: common_type(Numerus, Option<Numerus>) must return Option<Numerus>, got {:?}",
        checker.types.get(resolved),
    );

    // Option<T> + nihil → Option<T> (not nihil)
    let joined = checker.common_type(opt_number, nihil, vacuous_span);
    let resolved = checker.resolve_inferred_type(joined);
    assert!(
        matches!(checker.types.get(resolved), Type::Option(inner) if *inner == number),
        "F-009: common_type(Option<Numerus>, nihil) must return Option<Numerus>, got {:?}",
        checker.types.get(resolved),
    );

    // nihil + Option<T> → Option<T>
    let joined = checker.common_type(nihil, opt_number, vacuous_span);
    let resolved = checker.resolve_inferred_type(joined);
    assert!(
        matches!(checker.types.get(resolved), Type::Option(inner) if *inner == number),
        "F-009: common_type(nihil, Option<Numerus>) must return Option<Numerus>, got {:?}",
        checker.types.get(resolved),
    );
}

// F-010: structural unify for Vector/Matrix/Sparsa/Atomic/Intervallum.
#[test]
fn unify_with_policy_handles_vector_matrix_sparse_atomic_interval() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();

    // Create all type constructors before the checker borrows types.
    let f32_id = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    let width_4 = types.intern_index(IndexExpr::Literal(4));
    let shape_2x2 = {
        let lit2 = types.intern_index(IndexExpr::Literal(2));
        types.intern_index(IndexExpr::Tuple(vec![lit2, lit2]))
    };
    let vec_a = types.vector_with_width(f32_id, width_4);
    let mat_a = types.matrix_with_shape(f32_id, shape_2x2);
    let sp_a = types.sparsa_with_shape(f32_id, shape_2x2);
    let atom_a = types.atomic(f32_id);
    let int_a = types.intervallum(f32_id);

    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let number = checker.number_type();
    let vacuous_span = radix_lexer::Span::default();

    // Create second set via checker.types
    let vec_b = checker.types.vector_with_width(number, width_4);
    let mat_b = checker.types.matrix_with_shape(number, shape_2x2);
    let sp_b = checker.types.sparsa_with_shape(number, shape_2x2);
    let atom_b = checker.types.atomic(number);
    let int_b = checker.types.intervallum(number);

    // Vector: unify element types, width must match
    let joined = checker.unify_join(
        vec_a,
        vec_b,
        vacuous_span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    let resolved = checker.resolve_inferred_type(joined);
    assert!(
        matches!(checker.types.get(resolved), Type::Vector(_, _)),
        "F-010: unify_join(Vector<f32,4>, Vector<signatus,4>) must produce a Vector, got {:?}",
        checker.types.get(resolved),
    );

    // Matrix: unify element types, shape must match
    let joined = checker.unify_join(
        mat_a,
        mat_b,
        vacuous_span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    let resolved = checker.resolve_inferred_type(joined);
    assert!(
        matches!(checker.types.get(resolved), Type::Matrix(_, _)),
        "F-010: unify_join(Matrix<f32,[2,2]>, Matrix<signatus,[2,2]>) must produce a Matrix, got {:?}",
        checker.types.get(resolved),
    );

    // Sparsa: unify element types, shape must match
    let joined = checker.unify_join(
        sp_a,
        sp_b,
        vacuous_span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    let resolved = checker.resolve_inferred_type(joined);
    assert!(
        matches!(checker.types.get(resolved), Type::Sparse(_, _)),
        "F-010: unify_join(Sparsa<f32,[2,2]>, Sparsa<signatus,[2,2]>) must produce a Sparsa, got {:?}",
        checker.types.get(resolved),
    );

    // Atomic: unify inner types
    let joined = checker.unify_join(
        atom_a,
        atom_b,
        vacuous_span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    let resolved = checker.resolve_inferred_type(joined);
    assert!(
        matches!(checker.types.get(resolved), Type::Atomic(_)),
        "F-010: unify_join(Atomic<f32>, Atomic<signatus>) must produce an Atomic, got {:?}",
        checker.types.get(resolved),
    );

    // Intervallum: unify inner types
    let joined = checker.unify_join(
        int_a,
        int_b,
        vacuous_span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    let resolved = checker.resolve_inferred_type(joined);
    assert!(
        matches!(checker.types.get(resolved), Type::Range(..)),
        "F-010: unify_join(Intervallum<f32>, Intervallum<signatus>) must produce an Intervallum, got {:?}",
        checker.types.get(resolved),
    );
}

// F-012: function type join must treat params contravariantly under Join.
#[test]
fn function_type_join_uses_contravariant_params() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();

    let f32_id = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    let float = types.primitive(Primitive::Float);
    let vacuum = types.primitive(Primitive::Void);

    // f1: (f32) → void  (narrower param)
    let sig_a = FuncSig {
        type_params: vec![],
        params: vec![ParamType {
            ty: f32_id,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: vacuum,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };
    let func_a = types.function(sig_a.clone());

    // f2: (float) → void  (wider param)
    let sig_b = FuncSig {
        type_params: vec![],
        params: vec![ParamType {
            ty: float,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: vacuum,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };
    let func_b = types.function(sig_b);

    // f3: (f32) → void (same param types, join should succeed)
    // Pre-create before checker borrow so the join test below does not
    // double-borrow `types`.
    let func_c = types.function(FuncSig {
        type_params: vec![],
        params: vec![ParamType {
            ty: f32_id,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: vacuum,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    });

    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let vacuous_span = radix_lexer::Span::default();

    // Sanity: f32 is assignable to float (widening), but not vice versa.
    let f32_resolved = checker.resolve_inferred_type(f32_id);
    let float_resolved = checker.resolve_inferred_type(float);
    assert!(
        !checker.types.is_assignable(float_resolved, f32_resolved),
        "F-012 precondition: fractus must not be assignable to f32 (narrowing)"
    );
    assert!(
        checker.types.is_assignable(f32_resolved, float_resolved),
        "F-012 precondition: f32 must be assignable to fractus (widening)"
    );

    // Under the old covariant Join, (f32)→void and (float)→void would
    // unsoundly join to (float)→void (wider param). Under the fixed
    // contravariant Join using Assign for params, incompatible param types
    // cause the join to fail because Assign checks is_assignable(param_b, param_a)
    // = is_assignable(float, f32) = false.
    let joined = checker.unify_join(
        func_a,
        func_b,
        vacuous_span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    let resolved = checker.resolve_inferred_type(joined);
    assert!(
        matches!(checker.types.get(resolved), Type::Error),
        "F-012: function join with incompatible param types must fail (was unsoundly covariant); got {:?}",
        checker.types.get(resolved),
    );

    // When params are the same, join should succeed contravariantly.
    let joined = checker.unify_join(
        func_a,
        func_c,
        vacuous_span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    let resolved = checker.resolve_inferred_type(joined);
    assert!(
        !matches!(checker.types.get(resolved), Type::Error),
        "F-012: function join with same param types must succeed",
    );
}

// The join must retain only guarantees shared by both callable types.
#[test]
fn function_qualifier_join_keeps_only_shared_guarantees() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let number = types.primitive(Primitive::Int);
    let mut sig = |is_capturing, is_pure| {
        types.function(FuncSig {
            type_params: vec![],
            params: vec![ParamType {
                ty: number,
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
            }],
            ret: number,
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing,
            is_pure,
            is_readonly: false,
            is_static: false,
        })
    };
    let free_pure = sig(false, true);
    let capturing_pure = sig(true, true);
    let free_impure = sig(false, false);
    let capturing_impure = sig(true, false);
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let span = radix_lexer::Span::default();

    for (a, b, expected_capturing, expected_pure) in [
        (free_pure, capturing_pure, true, true),
        (capturing_pure, free_pure, true, true),
        (free_pure, free_impure, false, false),
        (free_impure, free_pure, false, false),
        (capturing_pure, free_impure, true, false),
        (free_impure, capturing_pure, true, false),
        (free_pure, free_pure, false, true),
        (capturing_impure, capturing_impure, true, false),
    ] {
        let joined = checker.unify_join(a, b, span, radix_diagnostics::DiagnosticId::TypeMismatch);
        assert!(
            checker.errors.is_empty(),
            "unexpected diagnostics: {:?}",
            checker.errors
        );
        let joined = checker.resolve_inferred_type(joined);
        assert!(
            matches!(checker.types.get(joined), Type::Func(sig)
                if sig.is_capturing == expected_capturing && sig.is_pure == expected_pure),
            "unexpected callable join: {:?}",
            checker.types.get(joined),
        );
    }
}

#[test]
fn function_qualifier_static_unification_and_join() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let number = types.primitive(Primitive::Int);
    let mut sig = |is_pure, is_static| {
        types.function(FuncSig {
            type_params: vec![],
            params: vec![ParamType {
                ty: number,
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
            }],
            ret: number,
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure,
            is_readonly: false,
            is_static,
        })
    };
    let plain = sig(false, false);
    let static_only = sig(false, true);
    let pure_static = sig(true, true);
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let span = radix_lexer::Span::default();

    // static <: allocating
    let _ = checker.unify_assign_issue(
        static_only,
        plain,
        span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    assert!(checker.errors.is_empty(), "{:?}", checker.errors);
    let _ = checker.unify_assign_issue(
        pure_static,
        static_only,
        span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    assert!(checker.errors.is_empty(), "{:?}", checker.errors);

    // Join retains static only when both arms are static.
    let joined_both = checker.unify_join(
        static_only,
        pure_static,
        span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    let joined_both = checker.resolve_inferred_type(joined_both);
    assert!(matches!(
        checker.types.get(joined_both),
        Type::Func(sig) if !sig.is_pure && sig.is_static
    ));
    let joined_one = checker.unify_join(
        static_only,
        plain,
        span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    let joined_one = checker.resolve_inferred_type(joined_one);
    assert!(matches!(
        checker.types.get(joined_one),
        Type::Func(sig) if !sig.is_pure && !sig.is_static
    ));

    // allocating is not assignable to static
    let _ = checker.unify_assign_issue(
        plain,
        static_only,
        span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    assert!(
        !checker.errors.is_empty(),
        "expected mismatch assigning non-static to static"
    );
}

// A-199: a `sponte` slot and a merely defaulted slot are distinct parameter
// kinds (`types.equals` compares `sponte`), so unifying two function types
// that differ only there must fail in both argument orders rather than keep
// whichever `sponte` the left operand carried.
#[test]
fn function_unify_rejects_params_differing_only_in_sponte() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();

    let number = types.primitive(Primitive::Int);
    let vacuum = types.primitive(Primitive::Void);
    let mut sig_of = |sponte: bool| {
        types.function(FuncSig {
            type_params: vec![],
            params: vec![ParamType {
                ty: number,
                mode: SemanticParamMode::Owned,
                optional: true,
                sponte,
            }],
            ret: vacuum,
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        })
    };
    let sponte_fn = sig_of(true);
    let defaulted_fn = sig_of(false);
    let sponte_again = sig_of(true);

    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let span = radix_lexer::Span::default();

    for (left, right) in [(sponte_fn, defaulted_fn), (defaulted_fn, sponte_fn)] {
        let joined = checker.unify_join(
            left,
            right,
            span,
            radix_diagnostics::DiagnosticId::TypeMismatch,
        );
        let resolved = checker.resolve_inferred_type(joined);
        assert!(
            matches!(checker.types.get(resolved), Type::Error),
            "A-199: sponte vs defaulted slot must not unify; got {:?}",
            checker.types.get(resolved),
        );
    }

    let joined = checker.unify_join(
        sponte_fn,
        sponte_again,
        span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    let resolved = checker.resolve_inferred_type(joined);
    assert!(
        !matches!(checker.types.get(resolved), Type::Error),
        "A-199: two sponte slots must still unify",
    );
}

// PRP-076: occurs_in must traverse type_param_constraints.
#[test]
fn occurs_in_detects_var_in_type_param_constraints() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);

    let infer = checker.fresh_infer();
    let number = checker.number_type();

    let sig = FuncSig {
        type_params: vec![GenericParamDescriptor {
            domain: None,
            name: Symbol(0),
            sort: GenericParamSort::Type,
            constraint: TypeParamConstraint::OneOf(vec![infer, number]),
            default: None,
        }],
        params: vec![],
        ret: number,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };
    let func_ty = checker.types.function(sig);

    assert!(
        checker.occurs_in(InferVar(0), func_ty),
        "occurs_in must detect var inside type_param_constraints::OneOf",
    );
}

#[test]
fn occurs_in_ignores_any_constraint() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);

    let number = checker.number_type();

    // Create a FuncSig with TypeParamConstraint::Any (no TypeId references).
    let sig = FuncSig {
        type_params: vec![GenericParamDescriptor {
            domain: None,
            name: Symbol(0),
            sort: GenericParamSort::Type,
            constraint: TypeParamConstraint::Any,
            default: None,
        }],
        params: vec![],
        ret: number,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };
    let func_ty = checker.types.function(sig);

    // var 999 does not occur anywhere — confirms Any never produces a false positive.
    assert!(
        !checker.occurs_in(InferVar(999), func_ty),
        "occurs_in must not false-positive through TypeParamConstraint::Any",
    );
}

// A-198: every collection shape that carries a type child must be walked by
// the occurs check, or `T = queue<T>` binds a cyclic substitution.
#[test]
fn occurs_in_walks_queue_stack_ledger_bounded_and_intersection() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);

    let infer = checker.fresh_infer();
    let number = checker.number_type();
    let capacity = checker
        .types
        .intern_index(radix_types::IndexExpr::Literal(4));

    let shapes = [
        ("queue", checker.types.queue(infer)),
        ("stack", checker.types.stack(infer)),
        (
            "bounded lista",
            checker.types.bounded_array(infer, capacity),
        ),
        (
            "bounded queue",
            checker.types.bounded_queue(infer, capacity),
        ),
        (
            "bounded stack",
            checker.types.bounded_stack(infer, capacity),
        ),
        ("ledger key", checker.types.ledger(infer, number)),
        ("ledger value", checker.types.ledger(number, infer)),
        (
            "intersection",
            checker
                .types
                .intern(Type::Intersection(vec![number, infer])),
        ),
    ];

    for (label, ty) in shapes {
        assert!(
            checker.occurs_in(InferVar(0), ty),
            "occurs_in must detect the var inside {label}",
        );
    }
}

// A-197: the expression dispatcher saves the pending failable-call conversion
// on entry and must hand it back on every exit, including the named-error
// returns of the inferred-constructor desugars.
#[test]
fn check_expr_early_return_restores_pending_conversion() {
    use radix_hir::{HirExpression, HirExpressionKind, HirId};

    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let span = radix_lexer::Span::default();

    // `_ [ … ]` with no expected type: the bracket-literal desugar names the
    // error and settles the node before the ordinary check runs.
    let hole = checker.fresh_infer();
    let mut expr = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Ascribe {
            source: Box::new(HirExpression {
                id: HirId(2),
                kind: HirExpressionKind::Array(Vec::new()),
                ty: None,
                span,
            }),
            target: hole,
            entries: None,
        },
        ty: None,
        span,
    };

    checker.expr_handoff.pending_conversion = Some(DefId(7));
    let ty = checker.check_expr_with_expected(&mut expr, None);

    assert_eq!(ty, checker.error_type, "the hole has no expected type");
    assert_eq!(
        checker.expr_handoff.pending_conversion,
        Some(DefId(7)),
        "an early return must restore the saved pending conversion",
    );
}

// The Applied arm delegates its paired-argument walk to `unify_applied_args`:
// type slots unify invariantly, size slots stay equal at an absent boundary,
// and a kind mismatch fails the join with the caller's issue.
#[test]
fn unify_applied_args_pairs_type_and_size_slots() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let span = radix_lexer::Span::default();

    let base = checker.types.intern(Type::Struct(DefId(7)));
    let number = checker.number_type();
    let float = checker.float_type();
    let width = checker.types.intern_index(IndexExpr::Literal(4));

    let applied = |checker: &mut TypeChecker<'_>, type_arg| {
        checker.types.intern(Type::Applied(
            base,
            vec![type_arg, radix_types::AppliedArg::Size(width)],
        ))
    };
    let left = applied(&mut checker, radix_types::AppliedArg::Type(number));
    let same = applied(&mut checker, radix_types::AppliedArg::Type(number));
    let other = applied(&mut checker, radix_types::AppliedArg::Type(float));

    // Type arguments are invariant: a different argument is a mismatch, not a
    // join to the wider one.
    checker.unify_join(
        left,
        other,
        span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    assert!(!checker.errors.is_empty());
    checker.errors.clear();

    let joined = checker.unify_join(
        left,
        same,
        span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    assert!(checker.errors.is_empty(), "{:?}", checker.errors);
    let resolved = checker.resolve_inferred_type(joined);
    assert!(
        matches!(checker.types.get(resolved), Type::Applied(_, args) if args.len() == 2),
        "expected paired Applied, got {:?}",
        checker.types.get(resolved),
    );

    // Kind mismatch: a `Size` slot paired with a `Type` slot reports `issue`.
    let size_only = checker.types.intern(Type::Applied(
        base,
        vec![radix_types::AppliedArg::Size(width)],
    ));
    let type_only = checker.types.intern(Type::Applied(
        base,
        vec![radix_types::AppliedArg::Type(number)],
    ));
    let failed = checker.unify_join(
        size_only,
        type_only,
        span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    assert!(!checker.errors.is_empty());
    assert_eq!(failed, checker.error_type);
}

/// A-03 residual: the Atomic and Record arms exist in `unify_with_policy`; this
/// pins the inference bind they perform. The fallback `is_assignable` cannot
/// see checker-local inference holes, so a missing bind would surface as a
/// spurious SEM010 at the generic call site.
#[test]
fn unify_with_policy_binds_infer_inside_atomic_and_record() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let span = radix_lexer::Span::default();
    let number = checker.number_type();

    let atomic_hole = checker.fresh_infer();
    let atomic_infer = checker.types.atomic(atomic_hole);
    let atomic_number = checker.types.atomic(number);
    let atomic_joined = checker.unify_join(
        atomic_infer,
        atomic_number,
        span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    let atomic_resolved = checker.resolve_inferred_type(atomic_joined);
    assert_eq!(
        atomic_resolved,
        atomic_number,
        "atomic<T> must bind T := signatus, got {:?}",
        checker.types.get(atomic_resolved)
    );

    let field = radix_lexer::Symbol(900);
    let record_hole = checker.fresh_infer();
    let record_infer = checker.types.record([(field, record_hole)]);
    let record_number = checker.types.record([(field, number)]);
    let record_joined = checker.unify_join(
        record_infer,
        record_number,
        span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    let record_resolved = checker.resolve_inferred_type(record_joined);
    assert_eq!(
        record_resolved,
        record_number,
        "record field hole must bind to signatus, got {:?}",
        checker.types.get(record_resolved)
    );
}
