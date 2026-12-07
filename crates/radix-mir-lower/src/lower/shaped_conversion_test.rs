//! Whole-shaped conversion identity through analysis, MIR validation and host lowering.

use super::byte_slice_view_pipeline_test::with_lowered_case;
use radix_mir::{MirConversionFlavor, MirIntrinsic, MirOperand, MirPlaceBase, MirProgram, MirStatementKind};
use radix_types::{NumericWidth, Primitive, Type, TypeTable};

/// One lowered runtime conversion: source and destination types, `via` policy
/// word count, whether a `⊥` default rides along, and the call's operands.
#[derive(Debug)]
struct Cast {
    flavor: MirConversionFlavor,
    source: Type,
    target: Type,
    policies: usize,
    has_default: bool,
    recovery: Option<MirOperand>,
    args: Vec<MirOperand>,
}

/// Every runtime conversion in a program, in statement order.
fn casts(program: &MirProgram, types: &TypeTable) -> Vec<Cast> {
    let mut found = Vec::new();
    for function in &program.functions {
        for block in &function.blocks {
            for statement in &block.statements {
                let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                    continue;
                };
                let MirIntrinsic::Convert(conversion) = &call.intrinsic else {
                    continue;
                };
                found.push(Cast {
                    flavor: conversion.flavor,
                    source: types.get(conversion.source_ty.semantic_id()).clone(),
                    target: types.get(conversion.target_ty.semantic_id()).clone(),
                    policies: conversion.params.len(),
                    has_default: conversion.recovery.is_some(),
                    recovery: conversion.recovery.clone(),
                    args: call.args.clone(),
                });
            }
        }
    }
    found
}

/// Number of runtime calls in a program.
fn runtime_calls(program: &MirProgram) -> usize {
    program
        .functions
        .iter()
        .map(|function| {
            function
                .blocks
                .iter()
                .map(|block| {
                    block
                        .statements
                        .iter()
                        .filter(|statement| matches!(statement.kind, MirStatementKind::RuntimeCall { .. }))
                        .count()
                })
                .sum::<usize>()
        })
        .sum()
}

fn sized(types: &TypeTable, ty: &Type, prim: Primitive, width: NumericWidth) -> (Primitive, NumericWidth) {
    let elem = match ty {
        Type::Tensor(elem, _) | Type::Vector(elem, _) | Type::Matrix(elem, _) => types.get(*elem),
        _ => panic!("not a shaped aggregate: {ty:?}"),
    };
    let Type::SizedNumeric(found_prim, found_width) = elem else {
        panic!("not a sized numeric element: {ty:?}");
    };
    assert!(*found_prim == prim && *found_width == width, "{ty:?}");
    (*found_prim, *found_width)
}

fn shape(ty: &Type) -> radix_types::IndexId {
    match *ty {
        Type::Tensor(_, shape) | Type::Vector(_, shape) | Type::Matrix(_, shape) => shape,
        _ => panic!("not a shaped aggregate: {ty:?}"),
    }
}

fn direct_place(operand: &MirOperand) -> bool {
    matches!(operand, MirOperand::Place(place) if matches!(place.base, MirPlaceBase::Local(_)) && place.projections.is_empty())
}

/// Each family's expression cast is one whole-shape conversion of a directly read
/// source: same shape, target element swapped, no extra runtime call.
#[test]
fn shaped_expression_cast_lowers_to_one_whole_shape_conversion_per_family() {
    for (source, dest) in [
        ("tensor<i32, [2, 3]>", "tensor<f32, [2, 3]>"),
        ("vector<i32, [4]>", "vector<f32, [4]>"),
        ("matrix<i32, [2, 3]>", "matrix<f32, [2, 3]>"),
    ] {
        let source = format!("functio widen({source} src) → {dest} {{ redde src ↠ f32 }}");
        with_lowered_case(&source, "la", false, |program, types| {
            let casts = casts(program, types);
            assert_eq!(casts.len(), 1, "{source}: {casts:?}");
            assert_eq!(runtime_calls(program), 1, "{source}");
            for cast in &casts {
                assert_eq!(cast.flavor, MirConversionFlavor::Shaped);
                assert!(types.index_equals(shape(&cast.source), shape(&cast.target)));
                let from = sized(types, &cast.source, Primitive::Int, NumericWidth::I32);
                let to = sized(types, &cast.target, Primitive::Float, NumericWidth::F32);
                assert_ne!(from, to, "{source}");
                assert_eq!(cast.policies, 0, "{source}");
                assert!(!cast.has_default, "{source}");
                assert!(
                    cast.args.len() == 1 && cast.args.iter().all(direct_place),
                    "{source}: {:?}",
                    cast.args
                );
            }
        });
    }
}

/// The declaration form stores the converted value into the declared place.
#[test]
fn shaped_declaration_cast_stores_into_the_declared_place() {
    with_lowered_case(
        "functio into(tensor<i32, [2, 3]> src) → tensor<f32, [2, 3]> {\n    sit tensor<f32, [2, 3]> dest ↞ src\n    redde dest\n}",
        "la",
        false,
        |program, types| {
            let casts = casts(program, types);
            assert_eq!(casts.len(), 1, "{casts:?}");
            sized(types, &casts[0].source, Primitive::Int, NumericWidth::I32);
            sized(types, &casts[0].target, Primitive::Float, NumericWidth::F32);
            assert!(matches!(casts[0].target, Type::Tensor(..)), "{:?}", casts[0].target);
            assert_eq!(runtime_calls(program), 1);
            assert!(
                program.functions[0].locals.iter().any(|local| matches!(
                    types.get(local.ty.semantic_id()),
                    Type::Tensor(elem, _) if matches!(
                        types.get(*elem),
                        Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
                    )
                )),
                "the declared binding keeps the target element type"
            );
        },
    );
}

/// An eager `⊥` default rides each conversion as its recovery operand, typed as the
/// target element rather than the whole aggregate, and the program still validates.
#[test]
fn shaped_cast_default_rides_each_conversion_as_the_element_recovery() {
    for (source, dest) in [
        ("tensor<i32, [2, 3]>", "tensor<i8, [2, 3]>"),
        ("vector<i32, [4]>", "vector<i8, [4]>"),
        ("matrix<i32, [2, 3]>", "matrix<i8, [2, 3]>"),
    ] {
        let source = format!("functio narrow({source} src) → {dest} {{ redde src ↠ i8 ⊥ 0 }}");
        with_lowered_case(&source, "la", false, |program, types| {
            let casts = casts(program, types);
            assert_eq!(casts.len(), 1, "{source}: {casts:?}");
            assert_eq!(runtime_calls(program), 1, "{source}");
            for cast in &casts {
                assert_eq!(cast.flavor, MirConversionFlavor::Shaped);
                assert!(types.index_equals(shape(&cast.source), shape(&cast.target)));
                sized(types, &cast.source, Primitive::Int, NumericWidth::I32);
                sized(types, &cast.target, Primitive::Int, NumericWidth::I8);
                assert!(cast.has_default, "{source}: {casts:?}");
                assert!(
                    cast.args.len() == 1 && matches!(&cast.args[0], MirOperand::Temp(_)),
                    "{source}: {:?}",
                    cast.args
                );
            }
            // The default lands as the bare i8 element, not the aggregate (the
            // validator's element landing rule): every lane shares one operand.
            let recoveries: std::collections::BTreeSet<_> = casts
                .iter()
                .filter_map(|cast| cast.recovery.as_ref())
                .map(|operand| match operand {
                    MirOperand::Temp(temp) => (0, temp.0.to_string()),
                    MirOperand::Constant(constant) => (1, format!("{constant:?}")),
                    other => panic!("{source}: unexpected default operand: {other:?}"),
                })
                .collect();
            assert_eq!(recoveries.len(), 1, "{source}: the default lowers once");
        });
    }
}

#[test]
fn shaped_fallback_emits_for_policies_defaults_and_all_host_families() {
    use super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner;
    for (fixture, locale) in [
        (
            include_str!("../../../../corpus/behavior/shaped-conversio/default-accepts/main.fab"),
            "la",
        ),
        (
            include_str!("../../../../corpus/behavior/shaped-conversio/runtime-elementwise/main.fab"),
            "en",
        ),
        (
            include_str!("../../../../corpus/behavior/shaped-conversio/single-evaluation/main.fab"),
            "en",
        ),
    ] {
        let body = fixture
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("+++ text stdout")
            .unwrap()
            .0;
        with_lowered_case_mode_and_interner(body, locale, true, false, |validated, interner| {
            let object = radix_mir_clif::emit_object_with_device(validated, interner, &Default::default())
                .unwrap_or_else(|err| panic!("host shaped conversion: {err:?}"));
            assert!(!object.bytes.is_empty());
            if locale == "en" && body.contains("via ceil") {
                let statements = validated
                    .program()
                    .functions
                    .iter()
                    .flat_map(|f| &f.blocks)
                    .flat_map(|b| &b.statements);
                assert_eq!(
                    statements
                        .filter(|s| matches!(s.kind, MirStatementKind::Call { .. }))
                        .count(),
                    1
                );
                let casts = casts(validated.program(), validated.validation().types.as_table());
                let cast = casts
                    .iter()
                    .find(|cast| cast.flavor == MirConversionFlavor::Shaped)
                    .expect("shaped cast");
                assert_eq!(cast.policies, 1);
                assert!(cast.has_default);
            }
        });
    }
}

#[test]
fn reference_tensor_conversions_lower_and_emit_for_clif() {
    use super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner;
    for case in [
        include_str!("../../../../corpus/reference/method/tensor/axis-int-mean.fab"),
        include_str!("../../../../corpus/reference/operator-group/tensor/lift-arith.fab"),
        include_str!("../../../../corpus/reference/type/trapped/authored-narrowing.fab"),
    ] {
        let source = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("\n+++ text stdout")
            .unwrap()
            .0;
        with_lowered_case_mode_and_interner(source, "en", true, false, |validated, interner| {
            let casts = casts(validated.program(), validated.validation().types.as_table());
            assert!(
                casts
                    .iter()
                    .any(|cast| cast.flavor == MirConversionFlavor::Shaped),
                "{casts:?}"
            );
            let object = radix_mir_clif::emit_object_with_device(validated, interner, &Default::default())
                .expect("tensor conversion host emission");
            assert!(!object.bytes.is_empty());
        });
    }
}
