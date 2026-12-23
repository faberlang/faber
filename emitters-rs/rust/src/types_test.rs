use super::*;
use crate::RustCodegen;
use radix_hir::{
    DefId, HirBlock, HirEnum, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem,
    HirItemKind, HirLiteral, HirModule, HirStatement, HirStatementKind,
};
use radix_lexer::Interner;
use radix_syntax::CallablePosture;

/// One generic parameter bound to its argument.
fn bind(parameter: Symbol, argument: TypeId) -> FxHashMap<Symbol, TypeId> {
    std::iter::once((parameter, argument)).collect()
}

fn empty_hir() -> HirModule {
    HirModule {
        items: vec![],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn named_enum_hir(def_id: DefId, name: radix_lexer::Symbol) -> HirModule {
    HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id,
            kind: HirItemKind::Enum(HirEnum {
                name,
                type_params: Vec::new(),
                commune_fields: Vec::new(),
                variants: Vec::new(),
            }),
            span: radix_diagnostics::Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn function_item(
    id: u32,
    def_id: u32,
    name: radix_lexer::Symbol,
    ret_ty: TypeId,
    err_ty: Option<TypeId>,
    body: HirBlock,
) -> HirItem {
    HirItem {
        annotations: Vec::new(),
        id: HirId(id),
        def_id: DefId(def_id),
        kind: HirItemKind::Function(Box::new(HirFunction {
            cli_args: None,
            name,
            type_params: Vec::new(),
            params: Vec::new(),
            ret_ty: Some(ret_ty),
            err_ty,
            body: Some(body),
            posture: CallablePosture::SyncFinite,
            is_async: false,
            is_generator: false,
            is_kernel: false,
            is_arena: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        })),
        span: radix_diagnostics::Span::default(),
    }
}

fn return_int_body(stmt_id: u32, expr_id: u32, ret_ty: TypeId) -> HirBlock {
    HirBlock {
        statements: vec![HirStatement {
            id: HirId(stmt_id),
            kind: HirStatementKind::Return(Some(HirExpression {
                id: HirId(expr_id),
                kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
                ty: Some(ret_ty),
                span: radix_diagnostics::Span::default(),
            })),
            span: radix_diagnostics::Span::default(),
        }],
        expr: None,
        span: radix_diagnostics::Span::default(),
        ..Default::default()
    }
}

fn return_call_body(
    stmt_id: u32,
    call_id: u32,
    path_id: u32,
    callee: DefId,
    ret_ty: TypeId,
) -> HirBlock {
    HirBlock {
        statements: vec![HirStatement {
            id: HirId(stmt_id),
            kind: HirStatementKind::Return(Some(HirExpression {
                id: HirId(call_id),
                kind: HirExpressionKind::Call(
                    Box::new(HirExpression {
                        id: HirId(path_id),
                        kind: HirExpressionKind::Path(callee),
                        ty: None,
                        span: radix_diagnostics::Span::default(),
                    }),
                    Vec::new(),
                    Vec::new(),
                    None,
                ),
                ty: Some(ret_ty),
                span: radix_diagnostics::Span::default(),
            })),
            span: radix_diagnostics::Span::default(),
        }],
        expr: None,
        span: radix_diagnostics::Span::default(),
        ..Default::default()
    }
}

fn tensor_type(types: &mut TypeTable) -> TypeId {
    let elem = types.primitive(Primitive::Float);
    let shape = types.rank0_shape();
    types.tensor_with_shape(elem, shape)
}

#[test]
fn explicit_type_args_remap_tuple_and_bounded_container_elements() {
    let mut interner = Interner::new();
    let generic = interner.intern("T");
    let mut types = TypeTable::new();
    let parameter = types.intern(Type::Param(generic));
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);
    let capacity = types.intern_index(radix_types::IndexExpr::Literal(2));
    let tuple = types.intern(Type::Tuple(vec![parameter, number]));
    let bounded = types.intern(Type::BoundedArray {
        element: parameter,
        capacity,
    });

    let tuple_expected = types.intern(Type::Tuple(vec![text, number]));
    let bounded_expected = types.intern(Type::BoundedArray {
        element: text,
        capacity,
    });

    assert_eq!(
        substitute_bound_type_params(&types, &bind(generic, text), tuple),
        tuple_expected,
    );
    assert_eq!(
        substitute_bound_type_params(&types, &bind(generic, text), bounded),
        bounded_expected,
    );
}

#[test]
fn explicit_type_args_remap_each_container_shape() {
    let mut interner = Interner::new();
    let generic = interner.intern("T");
    let mut types = TypeTable::new();
    let parameter = types.intern(Type::Param(generic));
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);
    let capacity = types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = types.rank0_shape();
    let immutable = SemanticMutability::Immutable;

    let cases = [
        (Type::Array(parameter), Type::Array(text)),
        (
            Type::BoundedArray {
                element: parameter,
                capacity,
            },
            Type::BoundedArray {
                element: text,
                capacity,
            },
        ),
        (
            Type::BoundedQueue {
                element: parameter,
                capacity,
            },
            Type::BoundedQueue {
                element: text,
                capacity,
            },
        ),
        (
            Type::BoundedStack {
                element: parameter,
                capacity,
            },
            Type::BoundedStack {
                element: text,
                capacity,
            },
        ),
        (
            Type::Tuple(vec![parameter, number]),
            Type::Tuple(vec![text, number]),
        ),
        (Type::Map(parameter, number), Type::Map(text, number)),
        (Type::Set(parameter), Type::Set(text)),
        (Type::Option(parameter), Type::Option(text)),
        (Type::Promise(parameter), Type::Promise(text)),
        (
            Type::PromiseFailable(parameter, number),
            Type::PromiseFailable(text, number),
        ),
        (Type::Cursor(parameter), Type::Cursor(text)),
        (
            Type::AsyncCursor(parameter, number),
            Type::AsyncCursor(text, number),
        ),
        (
            Type::Range(parameter, capacity),
            Type::Range(text, capacity),
        ),
        (Type::Ref(immutable, parameter), Type::Ref(immutable, text)),
        (Type::Tensor(parameter, shape), Type::Tensor(text, shape)),
        (
            Type::Vector(parameter, capacity),
            Type::Vector(text, capacity),
        ),
        (Type::Matrix(parameter, shape), Type::Matrix(text, shape)),
        (Type::Sparse(parameter, shape), Type::Sparse(text, shape)),
        (
            Type::Union(vec![parameter, number]),
            Type::Union(vec![text, number]),
        ),
        (
            Type::Intersection(vec![parameter]),
            Type::Intersection(vec![text]),
        ),
    ];

    for (input, expected) in cases {
        let input = types.intern(input);
        let expected = types.intern(expected);
        assert_eq!(
            substitute_bound_type_params(&types, &bind(generic, text), input),
            expected,
            "every container shape must remap its declared parameter",
        );
    }

    // WHY: `find_equal` peels alias wrappers, so an alias of `T` remaps to
    // the substituted target instead of a fresh alias entry.
    let alias = types.intern(Type::Alias(DefId(99), parameter));
    assert_eq!(
        substitute_bound_type_params(&types, &bind(generic, text), alias),
        text,
    );
}

#[test]
fn matching_text_channels_are_accepted() {
    let hir = empty_hir();
    let interner = Interner::new();
    let types = TypeTable::new();
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let text = types.primitive(Primitive::String);
    assert!(ensure_matching_failable_error_types(&codegen, Some(text), Some(text), &types).is_ok());
}

#[test]
fn list_error_channels_preserve_payload_and_propagation() {
    let mut interner = Interner::new();
    let error_name = interner.intern("ValidationError");
    let callee_name = interner.intern("validate");
    let caller_name = interner.intern("check");
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let error = types.intern(Type::Enum(DefId(1)));
    let errors = types.array(error);
    let other_errors = types.array(number);
    let mut hir = named_enum_hir(DefId(1), error_name);
    hir.items.push(function_item(
        20,
        20,
        callee_name,
        number,
        Some(errors),
        return_int_body(21, 22, number),
    ));
    hir.items.push(function_item(
        30,
        30,
        caller_name,
        number,
        Some(errors),
        return_call_body(31, 32, 33, DefId(20), number),
    ));

    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    assert_eq!(
        failable_error_type_to_rust(&codegen, Some(errors), &types).unwrap(),
        "Vec<ValidationError>"
    );
    assert!(error_type_resolves_for_emission(&codegen, errors, &types));
    assert!(
        ensure_matching_failable_error_types(&codegen, Some(errors), Some(other_errors), &types)
            .is_err()
    );
    let output =
        crate::generate_module(&hir, &types, &interner).expect("list error channel must emit");
    assert!(output.code.contains("Result<i64, Vec<ValidationError>>"));
    assert!(output.code.contains("validate()?"));
}

#[test]
fn list_error_channels_reject_unsupported_elements_and_unresolved_nominals() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let unsupported = types.set(number);
    let list = types.array(unsupported);
    let missing = types.intern(Type::Enum(DefId(99)));
    let missing_list = types.array(missing);
    let hir = empty_hir();
    let interner = Interner::new();
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    assert!(failable_error_type_to_rust(&codegen, Some(list), &types).is_err());
    assert!(!error_type_resolves_for_emission(
        &codegen,
        missing_list,
        &types
    ));
}

#[test]
fn heterogeneous_primitive_channels_are_rejected() {
    let hir = empty_hir();
    let interner = Interner::new();
    let types = TypeTable::new();
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);
    let error = ensure_matching_failable_error_types(&codegen, Some(number), Some(text), &types)
        .expect_err("textus vs numerus must stay rejected");
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.value == "rust_failable_error_type_mismatch")
    );
}

#[test]
fn staged_carrier_tensor_vs_string_is_accepted() {
    let hir = empty_hir();
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let tensor = tensor_type(&mut types);
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    assert!(
        ensure_matching_failable_error_types(&codegen, Some(text), Some(tensor), &types).is_ok(),
        "dense-rmsnorm pattern: callee tensor vs enclosing String"
    );
}

#[test]
fn staged_carrier_tensor_vs_math_error_is_accepted() {
    let mut interner = Interner::new();
    let math_error = interner.intern("MathError");
    let math_def = DefId(10);
    let hir = named_enum_hir(math_def, math_error);
    let mut types = TypeTable::new();
    let math_ty = types.intern(Type::Enum(math_def));
    let tensor = tensor_type(&mut types);
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    assert!(
        ensure_matching_failable_error_types(&codegen, Some(math_ty), Some(tensor), &types).is_ok(),
        "dense-model pattern: callee tensor vs enclosing MathError"
    );
}

#[test]
fn remapped_foreign_tensor_nominal_vs_string_is_accepted() {
    let mut interner = Interner::new();
    let tensor_name = interner.intern("tensor");
    let tensor_def = DefId(1);
    let hir = named_enum_hir(tensor_def, tensor_name);
    let mut types = TypeTable::new();
    let leaked = types.intern(Type::Enum(tensor_def));
    let text = types.primitive(Primitive::String);
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    assert!(
        ensure_matching_failable_error_types(&codegen, Some(text), Some(leaked), &types).is_ok(),
        "leaked sibling def that renders as `tensor` vs String"
    );
}

#[test]
fn remapped_foreign_tensor_nominal_vs_math_error_is_accepted() {
    let mut interner = Interner::new();
    let tensor_name = interner.intern("tensor");
    let math_name = interner.intern("MathError");
    let tensor_def = DefId(1);
    let math_def = DefId(10);
    let hir = HirModule {
        items: vec![
            HirItem {
                annotations: Vec::new(),
                id: HirId(1),
                def_id: tensor_def,
                kind: HirItemKind::Enum(HirEnum {
                    name: tensor_name,
                    type_params: Vec::new(),
                    commune_fields: Vec::new(),
                    variants: Vec::new(),
                }),
                span: radix_diagnostics::Span::default(),
            },
            HirItem {
                annotations: Vec::new(),
                id: HirId(2),
                def_id: math_def,
                kind: HirItemKind::Enum(HirEnum {
                    name: math_name,
                    type_params: Vec::new(),
                    commune_fields: Vec::new(),
                    variants: Vec::new(),
                }),
                span: radix_diagnostics::Span::default(),
            },
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut types = TypeTable::new();
    let leaked = types.intern(Type::Enum(tensor_def));
    let math_ty = types.intern(Type::Enum(math_def));
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    assert!(
        ensure_matching_failable_error_types(&codegen, Some(math_ty), Some(leaked), &types).is_ok(),
        "leaked sibling def that renders as `tensor` vs MathError"
    );
}

#[test]
fn alias_of_matching_enum_is_accepted() {
    let mut interner = Interner::new();
    let math_error = interner.intern("MathError");
    let math_def = DefId(10);
    let alias_def = DefId(11);
    let hir = named_enum_hir(math_def, math_error);
    let mut types = TypeTable::new();
    let math_ty = types.intern(Type::Enum(math_def));
    let alias_ty = types.intern(Type::Alias(alias_def, math_ty));
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    assert!(
        ensure_matching_failable_error_types(&codegen, Some(math_ty), Some(alias_ty), &types)
            .is_ok()
    );
}

#[test]
fn ratio_record_type_renders_structurally_in_sorted_label_order() {
    let hir = empty_hir();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let g = interner.intern("g");
    let w = interner.intern("w");
    let float = types.primitive(Primitive::Float);
    let number = types.primitive(Primitive::Int);
    let mut fields = handroll::FxHashMap::default();
    fields.insert(w, number);
    fields.insert(g, float);
    let record = types.intern(Type::Record(fields));
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);

    assert_eq!(
        type_to_rust(&codegen, record, &types),
        "struct { g: f64, w: i64 }"
    );
}

/// End-to-end: a failable staged-carrier callee whose error `TypeId` is the
/// `tensor` nominal, called from ⇥ `MathError` and from an implicit String
/// channel, must compile. This is the dense-rmsnorm / dense-model pattern.
#[test]
fn staged_carrier_call_chain_compiles_for_math_error_and_string() {
    let mut interner = Interner::new();
    let callee_name = interner.intern("construct");
    let math_caller_name = interner.intern("mapped");
    let string_caller_name = interner.intern("entry");
    let tensor_name = interner.intern("tensor");
    let math_name = interner.intern("MathError");
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let tensor_err = types.intern(Type::Enum(DefId(1)));
    let math_err = types.intern(Type::Enum(DefId(10)));

    let hir = HirModule {
        items: vec![
            HirItem {
                annotations: Vec::new(),
                id: HirId(1),
                def_id: DefId(1),
                kind: HirItemKind::Enum(HirEnum {
                    name: tensor_name,
                    type_params: Vec::new(),
                    commune_fields: Vec::new(),
                    variants: Vec::new(),
                }),
                span: radix_diagnostics::Span::default(),
            },
            HirItem {
                annotations: Vec::new(),
                id: HirId(2),
                def_id: DefId(10),
                kind: HirItemKind::Enum(HirEnum {
                    name: math_name,
                    type_params: Vec::new(),
                    commune_fields: Vec::new(),
                    variants: Vec::new(),
                }),
                span: radix_diagnostics::Span::default(),
            },
            function_item(
                20,
                20,
                callee_name,
                number,
                Some(tensor_err),
                return_int_body(21, 22, number),
            ),
            function_item(
                30,
                30,
                math_caller_name,
                number,
                Some(math_err),
                return_call_body(31, 32, 33, DefId(20), number),
            ),
            function_item(
                40,
                40,
                string_caller_name,
                number,
                None,
                return_call_body(41, 42, 43, DefId(20), number),
            ),
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    crate::generate_module(&hir, &types, &interner)
        .expect("staged-carrier tensor vs String/MathError must compile");
}

// ── SCR-06: planned derive composition and const-generic fidelity ───────────

#[test]
fn planned_derive_attributes_render_only_proven_derives() {
    use crate::representation_plan::{
        DeriveEligibility, IndexFidelity, RustDerives, TypeRepresentationPlan,
    };
    use radix_types::CapabilityReason;

    let ineligible = || DeriveEligibility::Ineligible(CapabilityReason::MissingFact);
    let row = TypeRepresentationPlan {
        derives: RustDerives {
            clone: DeriveEligibility::Eligible,
            copy: ineligible(),
            partial_eq: DeriveEligibility::Eligible,
            eq: ineligible(),
            hash: DeriveEligibility::Eligible,
            debug: DeriveEligibility::Eligible,
        },
        const_generics: Vec::new(),
        index_fidelity: IndexFidelity::Unsupported(CapabilityReason::MissingFact),
        generic_bounds: Vec::new(),
    };
    assert_eq!(
        planned_derive_attributes(&row),
        "#[derive(Clone, PartialEq, Hash, Debug)]",
        "unproven derives must not render"
    );
}

#[test]
fn plan_preserves_const_generics_follows_fidelity_decision() {
    use crate::representation_plan::{
        IndexFidelity, RustRepresentationPlan, TypeRepresentationPlan,
    };
    use radix_types::SolvedIndexedIdentity;

    let identity = Box::new(SolvedIndexedIdentity {
        width: None,
        capacity: None,
        rank: None,
        dimensions: Vec::new(),
        tuple_order: Vec::new(),
        size_arguments: Vec::new(),
    });
    let row = |fidelity: IndexFidelity| TypeRepresentationPlan {
        derives: crate::representation_plan::RustDerives {
            clone: crate::representation_plan::DeriveEligibility::Eligible,
            copy: crate::representation_plan::DeriveEligibility::Eligible,
            partial_eq: crate::representation_plan::DeriveEligibility::Eligible,
            eq: crate::representation_plan::DeriveEligibility::Eligible,
            hash: crate::representation_plan::DeriveEligibility::Eligible,
            debug: crate::representation_plan::DeriveEligibility::Eligible,
        },
        const_generics: Vec::new(),
        index_fidelity: fidelity,
        generic_bounds: Vec::new(),
    };

    let mut types = TypeTable::new();
    let number = types.primitive(radix_types::Primitive::Int);
    let width4 = types.intern_index(radix_types::IndexExpr::Literal(4));
    let width8 = types.intern_index(radix_types::IndexExpr::Literal(8));
    let width16 = types.intern_index(radix_types::IndexExpr::Literal(16));
    let preserve_ty = types.intern(Type::Vector(number, width4));
    let erase_ty = types.intern(Type::Vector(number, width8));
    let unrowed_ty = types.intern(Type::Vector(number, width16));

    let hir = empty_hir();
    let interner = Interner::new();
    let mut plan = RustRepresentationPlan::default();
    plan.types
        .insert(preserve_ty, row(IndexFidelity::Preserve(identity.clone())));
    plan.types.insert(
        erase_ty,
        row(IndexFidelity::ClosedWorldErase(identity.clone())),
    );
    let mut codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    codegen.set_representation_plan(plan);

    assert_eq!(
        plan_preserves_const_generics(&codegen, preserve_ty),
        Some(true)
    );
    assert_eq!(
        plan_preserves_const_generics(&codegen, erase_ty),
        Some(false)
    );
    assert_eq!(plan_preserves_const_generics(&codegen, unrowed_ty), None);
}

/// N7E-5: a policy-float cell is no longer refused at the Rust front door; it
/// lowers to the carrier of its width (the N7E-1 refusal is replaced).
#[test]
fn policy_float_cell_lowers_to_the_carrier_of_its_width() {
    let mut types = radix_types::TypeTable::new();
    let trapping = types.intern(radix_types::Type::PolicyFloat(
        radix_types::FloatPolicy::Trapping,
        radix_types::NumericWidth::F32,
    ));
    let saturating = types.intern(radix_types::Type::PolicyFloat(
        radix_types::FloatPolicy::Saturating,
        radix_types::NumericWidth::F64,
    ));
    let trapping_ranged = types.ranged_float(
        radix_types::FloatPolicy::Trapping,
        radix_types::NumericWidth::F32,
        0.0,
        1.0,
        true,
    );
    let saturating_ranged = types.ranged_float(
        radix_types::FloatPolicy::Saturating,
        radix_types::NumericWidth::F64,
        0.0,
        f64::INFINITY,
        false,
    );
    let interner = Interner::new();

    crate::generate_module(&empty_hir(), &types, &interner)
        .expect("a policy-float cell must not be refused");
    let hir = empty_hir();
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    assert_eq!(type_to_rust(&codegen, trapping, &types), "f32");
    assert_eq!(type_to_rust(&codegen, saturating, &types), "f64");
    assert_eq!(type_to_rust(&codegen, trapping_ranged, &types), "f32");
    assert_eq!(type_to_rust(&codegen, saturating_ranged, &types), "f64");
}

#[test]
fn integer_map_carrier_admission_is_limited_to_native_integer_keys() {
    use radix_types::NumericWidth;

    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let i32_key = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I32));
    let wrapping = types.intern(Type::ModularWord(NumericWidth::U64));
    let saturating = types.intern(Type::SaturatingWord(NumericWidth::I16));
    let alias = types.intern(Type::Alias(DefId(9000), int));
    let decimal = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::D64));
    let unbounded = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::Inf));
    let bits = types.intern(Type::Bits(radix_types::BitsWidth::B64));
    let generic = types.intern(Type::Param(interner.intern("K")));
    let module = empty_hir();
    let codegen = RustCodegen::new_with_types(&module, &interner, &types);

    for key in [int, i32_key, wrapping, saturating, alias] {
        assert_eq!(
            map_collection_to_rust(&codegen, key, int, &types),
            format!(
                "faber::IntegerMap<{}, i64>",
                type_to_rust(&codegen, key, &types)
            )
        );
        assert_eq!(
            empty_map_to_rust(&codegen, key, int, &types),
            format!(
                "faber::IntegerMap::<{}, i64>::default()",
                type_to_rust(&codegen, key, &types)
            )
        );
    }

    for key in [text, decimal, unbounded, bits, generic] {
        assert_eq!(
            map_collection_to_rust(&codegen, key, int, &types),
            format!(
                "std::collections::HashMap<{}, i64>",
                type_to_rust(&codegen, key, &types)
            )
        );
        assert_eq!(
            empty_map_to_rust(&codegen, key, int, &types),
            format!(
                "std::collections::HashMap::<{}, i64>::new()",
                type_to_rust(&codegen, key, &types)
            )
        );
    }
}

#[test]
fn numquam_error_channel_and_type_arg_lower_to_infallible() {
    let interner = Interner::new();
    let types = TypeTable::new();
    let numquam = types.primitive(Primitive::Never);
    let module = empty_hir();
    let codegen = RustCodegen::new_with_types(&module, &interner, &types);

    assert_eq!(
        type_arg_to_rust(&codegen, numquam, &types),
        "std::convert::Infallible"
    );
    assert_eq!(
        failable_error_type_to_rust(&codegen, Some(numquam), &types)
            .expect("numquam error channel must lower to Infallible"),
        "std::convert::Infallible"
    );
}

#[test]
fn partial_eq_support_matches_the_comparability_refuse_set() {
    // The carrier fallback refuses the erased-value and collection shapes the
    // semantic comparability screen refuses (`equality_comparability.rs`), and
    // admits a generic parameter: its equality is conditional on the
    // instantiation, carried by `T: PartialEq` bounds on the derived impl.
    let mut interner = Interner::new();
    let t_name = interner.intern("T");
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let width = types.intern_index(radix_types::IndexExpr::Literal(3));
    let refused = [
        types.set(int),
        types.intern(Type::Vector(int, width)),
        types.intern(Type::Matrix(int, width)),
        types.primitive(Primitive::Value),
        types.primitive(Primitive::Json),
        types.primitive(Primitive::Regex),
        types.primitive(Primitive::Match),
    ];
    let param = types.intern(Type::Param(t_name));
    let array = types.array(int);
    let hir = empty_hir();
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    for ty in refused {
        assert!(
            !type_supports_partial_eq(&codegen, ty, &types),
            "type {ty:?} must refuse the PartialEq fallback"
        );
    }
    assert!(type_supports_partial_eq(&codegen, param, &types));
    assert!(type_supports_partial_eq(&codegen, int, &types));
    assert!(type_supports_partial_eq(&codegen, array, &types));
}

#[test]
fn promise_error_parameter_remaps_to_canonical_empty_channel() {
    let mut interner = Interner::new();
    let e = interner.intern("E");
    let mut types = TypeTable::new();
    let parameter = types.intern(Type::Param(e));
    let never = types.primitive(Primitive::Never);
    let text = types.primitive(Primitive::String);
    let generic = types.promissum_failable(never, parameter);
    let infallible = types.promissum(never);
    let failable = types.promissum_failable(never, text);
    assert_eq!(
        substitute_bound_type_params(&types, &bind(e, never), generic),
        infallible
    );
    assert_eq!(
        substitute_bound_type_params(&types, &bind(e, text), generic),
        failable
    );
}
