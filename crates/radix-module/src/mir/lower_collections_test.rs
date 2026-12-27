use super::*;

#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
#[test]
fn executes_list_sort_direction_policy_corpus_cases_on_clif_jit() {
    use crate::mir::clif_harness_test::{ClifRunRequest, run_source_clif_jit};

    for (name, locale, fixture) in [
        (
            "sort-method-direction-policy",
            "en",
            include_str!("../../../../corpus/behavior/ordina-key/sort-method-direction-policy/main.fab"),
        ),
        (
            "sort-method-direction-policy-la",
            "la",
            include_str!("../../../../corpus/behavior/ordina-key/sort-method-direction-policy-la/main.fab"),
        ),
        (
            "sort-method-direction-policy-forward",
            "en",
            include_str!("../../../../corpus/behavior/ordina-key/sort-method-direction-policy-forward/main.fab"),
        ),
        (
            "sort-method-direction-policy-forward-la",
            "la",
            include_str!("../../../../corpus/behavior/ordina-key/sort-method-direction-policy-forward-la/main.fab"),
        ),
    ] {
        let (_, rest) = fixture.split_once("+++ faber\n").expect("faber section");
        let (source, expected) = rest
            .split_once("\n+++ text stdout\n")
            .expect("stdout section");
        let expected_lines: Vec<&str> = expected.lines().collect();
        let out = run_source_clif_jit(&ClifRunRequest::new(name, source).with_locale(locale));
        assert_eq!(out.assert_ok(), expected_lines.as_slice(), "stdout mismatch for {name}");
    }
}

#[test]
fn lowers_list_copy_view_methods() {
    let dump = dump_source(
        r"
incipit {
    sit _ res ← [1, 2, 3, 4, 5] ∷ lista<signatus>
    sit _ sectio ← res.sectio(1, 4)
    sit _ primaduo ← res.prima(2)
    sit _ ultimaduo ← res.ultima(2)
    sit _ omissaduo ← res.omissa(2)
    nota sectio, primaduo, ultimaduo, omissaduo
}
",
    );

    assert!(dump.contains("runtime collection slice"));
    assert!(dump.contains("runtime collection take"));
    assert!(dump.contains("runtime collection take_last"));
    assert!(dump.contains("runtime collection drop_first"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
    assert!(!dump.contains("path that does not resolve to a local value"));
}

#[test]
fn lowers_byte_list_count_windows_through_the_checked_helper() {
    let dump = dump_source(
        r"
incipit {
    sit _ octeti ← |01 02 03|
    sit _ ultimaduo ← octeti.ultima(2)
    sit _ omissaduo ← octeti.omissa(1)
    nota ultimaduo, omissaduo
}
",
    );

    assert!(dump.contains("try_call f1"));
    assert!(dump.contains("try_call f2"));
    assert!(dump.contains("runtime collection take_last"));
    assert!(dump.contains("runtime collection drop_first"));
    assert!(dump.contains("return_error"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn lowers_tensor_length_to_collection_length() {
    let dump = dump_source(
        r"
incipit {
    sit tensor<f32, []> empty_tensor ← vacua
    nota empty_tensor.longitudo()
}
",
    );

    assert!(dump.contains("runtime collection length"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn lowers_tensor_intrinsic_methods_to_collection_ops() {
    let dump = dump_source(
        r"
incipit {
    sit lista<f32> flat ← [1.0, 2.0, 3.0, 4.0]
    varia tf32[2, 2] grid ← flat ↦ tf32[2, 2]
    nota grid.shape()
    sit tf32[4] reshaped ← grid.reshape([4]).materialize()
    grid.ponde([0, 0], 9.0)
    sit f32 corner ← grid.accipe([0, 0])
    varia tf32[2, 2] filler ← tf32[2, 2] {}.reple(1.0)
    filler.reple(4.0)
    sit tf32[1, 2] slice ← grid.sectio(0, 1)
    sit lista<f32> out ← slice.flatten()
    sit tf32[2, 2] sum ← grid + filler
    sit tf32[2, 2] diff ← sum - filler
    sit tf32[2, 2] prod ← diff ⊙ grid
    nota prod.summa()
    nota prod.mean()
    nota reshaped.longitudo()
    nota corner
    nota out.longitudo()
}
",
    );

    for op in [
        "tensor_from_flat",
        "tensor_shape",
        "tensor_reshape",
        "tensor_set",
        "tensor_get",
        "tensor_create",
        "tensor_fill",
        "tensor_slice",
        "tensor_flatten",
        "tensor_add",
        "tensor_sub",
        "tensor_mul",
        "sum",
        "tensor_mean",
    ] {
        assert!(dump.contains(&format!("runtime collection {op}")), "missing {op} in:\n{dump}");
    }
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn lowers_symbolic_count_preserving_formata_to_tensor_reshape() {
    let case = include_str!("../../../../corpus/behavior/tensor-type-directed/symbolic-formata-static-count/main.fab");
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ text stdout")
        .unwrap()
        .0;
    let dump = dump_source(source);
    assert!(
        dump.contains("runtime collection tensor_reshape"),
        "missing tensor_reshape in:\n{dump}"
    );
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn lowers_assert_proven_symbolic_formata_to_tensor_reshape() {
    let case = include_str!("../../../../corpus/behavior/tensor-type-directed/formata-assert-count-proof/main.fab");
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ text stdout")
        .unwrap()
        .0;
    let dump = dump_source(source);
    assert!(
        dump.contains("runtime collection tensor_reshape"),
        "missing tensor_reshape in:\n{dump}"
    );
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn lowers_generic_tensor_formata_to_tensor_reshape() {
    let dump = dump_source(
        r"
incipit {
    sit lista<f32> flat ← [1.0, 2.0, 3.0, 4.0]
    varia tf32[2, 2] grid ← flat ↦ tf32[2, 2]
    sit tf32[4] view ← grid.formata<tf32[4]>()
    nota view.longitudo()
}
",
    );

    assert!(
        dump.contains("runtime collection tensor_reshape"),
        "missing tensor_reshape in:\n{dump}"
    );
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

fn assert_list_to_tensor_conversion_lowers_to_tensor_from_flat(source: &str) {
    let dump = dump_source(source);
    assert!(
        dump.contains("runtime collection tensor_from_flat"),
        "missing tensor_from_flat in:\n{dump}"
    );
    assert!(
        !dump.contains("runtime convert runtime"),
        "unexpected generic convert in:\n{dump}"
    );
}

#[test]
fn lowers_shaped_list_to_tensor_conversion_to_tensor_from_flat() {
    assert_list_to_tensor_conversion_lowers_to_tensor_from_flat(
        r"
incipit {
    sit lista<f32> flat ← [1.0, 2.0, 3.0, 4.0]
    sit tf32[2, 2] grid ← flat ↦ tf32[2, 2]
    nota grid.shape()
}
",
    );
}

#[test]
fn lowers_rectangular_list_literal_to_tensor_conversion_to_tensor_from_flat() {
    assert_list_to_tensor_conversion_lowers_to_tensor_from_flat(
        r"
incipit {
    sit tf32[2, 2] grid ← [[1.0, 2.0], [3.0, 4.0]] ↦ tf32[2, 2]
    nota grid.shape()
}
",
    );
}

#[test]
fn lowers_literal_list_to_narrow_float_tensor_conversion_to_tensor_from_flat() {
    // Typecheck admits the literal's untyped float constants into the `f32`
    // tensor element (padded snapshot route); lowering must take the same
    // route instead of leaving a generic aggregate-to-aggregate convert.
    assert_list_to_tensor_conversion_lowers_to_tensor_from_flat(
        r"
incipit {
    sit tf32[3] row ← [1.0, 2.0, 3.0] ↦ tf32[3]
    nota row.longitudo()
}
",
    );
}

#[test]
fn lowers_set_runtime_methods_to_intrinsics() {
    let dump = dump_source(
        r"
incipit {
    varia copia<signatus> left ← vacua
    varia copia<signatus> right ← vacua
    left.adde(1)
    right.adde(2)
    nota left.habet(1)
    nota left.dele(1)
    nota left.vacua()
    nota left.unio(right)
    nota left.intersectio(right)
    nota left.differentia(right)
    nota left.symmetrica(right)
    nota left.subseteq(right)
    nota left.supseteq(right)
    nota left.subset(right)
    nota left.supset(right)
}
",
    );

    assert!(dump.contains("runtime collection append"));
    assert!(dump.contains("runtime collection contains"));
    assert!(dump.contains("runtime collection delete"));
    assert!(dump.contains("runtime collection is_empty"));
    assert!(dump.contains("runtime collection union"));
    assert!(dump.contains("runtime collection intersection"));
    assert!(dump.contains("runtime collection difference"));
    assert!(dump.contains("runtime collection symmetric_difference"));
    assert!(dump.contains("runtime collection is_subset"));
    assert!(dump.contains("runtime collection is_superset"));
    assert!(dump.contains("runtime collection is_strict_subset"));
    assert!(dump.contains("runtime collection is_strict_superset"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn lowers_set_inclusion_glyphs_to_collection_ops() {
    let dump = dump_source(
        r"
incipit {
    varia copia<signatus> left ← vacua
    left.adde(1)
    varia copia<signatus> right ← vacua
    right.adde(1)
    right.adde(2)
    nota left ⊂ right
    nota left ⊆ right
    nota right ⊃ left
    nota right ⊇ left
}
",
    );

    assert!(dump.contains("runtime collection is_strict_subset"));
    assert!(dump.contains("runtime collection is_subset"));
    assert!(dump.contains("runtime collection is_strict_superset"));
    assert!(dump.contains("runtime collection is_superset"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn lowers_value_and_range_clamp_methods_to_interval_clamp() {
    let dump = dump_source(
        r"
incipit {
    sit intervallum<signatus> bounds ← 0‥10
    sit signatus exclusive ← bounds.clamp(15)
    sit signatus inclusive ← (0…10).clamp(15)
    sit intervallum<signatus> wide ← 0…20
    sit intervallum<signatus> narrowed ← wide.clamp(bounds)
    nota exclusive
    nota inclusive
    nota narrowed
}
",
    );

    assert_eq!(dump.matches("runtime collection interval_clamp").count(), 3, "{dump}");
}

#[test]
fn lowers_range_clamp_to_interval_clamp() {
    let dump = dump_source(
        r"
incipit {
    sit intervallum<signatus> wide ← 0‥10
    nota wide.clamp(2…8)
}
",
    );

    assert!(dump.contains("runtime collection interval_clamp"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn lowers_map_runtime_methods_to_intrinsics() {
    let dump = dump_source(
        r#"
incipit {
    varia tabula<textus, numerus> items ← vacua
    items.pone("a", 1)
    nota items.accipe("a")
    nota items.habet("a")
    nota items.dele("a")
    nota items.claves()
    nota items.valores()
    nota items.longitudo()
    nota items.vacua()
}
"#,
    );

    assert!(dump.contains("runtime collection put"));
    assert!(dump.contains("runtime collection index"));
    assert!(dump.contains("runtime collection contains"));
    assert!(dump.contains("runtime collection delete"));
    assert!(dump.contains("runtime collection keys"));
    assert!(dump.contains("runtime collection values"));
    assert!(dump.contains("runtime collection length"));
    assert!(dump.contains("runtime collection is_empty"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn edge_empty_map_has_lowers_to_collection_contains() {
    let dump = dump_source(
        r#"
incipit {
    sit tabula<textus, numerus> items ← vacua
    nota items.habet("a")
}
"#,
    );

    assert!(
        dump.contains("runtime collection contains"),
        "habet on empty tabula must lower to contains: {dump}"
    );
    assert!(
        dump.contains("construct map:"),
        "empty tabula init must lower to construct map: {dump}"
    );
}

#[test]
fn lowers_text_runtime_methods_to_intrinsics() {
    let dump = dump_source(
        r#"
incipit {
    sit _ nuntius ← " Ave Roma "
    nota nuntius.longitudo()
    nota nuntius.sectio(1, 4)
    nota nuntius.continet("Roma")
    nota nuntius.initium(" Ave")
    nota nuntius.finis(" ")
    nota nuntius.maiuscula()
    nota nuntius.minuscula()
    nota nuntius.recide()
    nota nuntius.divide(" ")
    nota nuntius.muta("Roma", "Munde")
}
"#,
    );

    assert!(dump.contains("runtime collection length"));
    assert!(dump.contains("runtime collection slice"));
    assert!(dump.contains("runtime collection contains"));
    assert!(dump.contains("runtime collection starts_with"));
    assert!(dump.contains("runtime collection ends_with"));
    assert!(dump.contains("runtime collection uppercase"));
    assert!(dump.contains("runtime collection lowercase"));
    assert!(dump.contains("runtime collection trim"));
    assert!(dump.contains("runtime collection split"));
    assert!(dump.contains("runtime collection replace"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn lowers_text_get_to_collection_index_intrinsic() {
    // LIB-MIR fire-22 F2 regression: lock the Text `accipe` registry row
    // (radix 43c0102ba). Without the row, collection_method_op → lookup
    // for (Text, accipe, 1) → None, and the call fails with the deferred
    // "method call before runtime/provider MIR lowering" diagnostic.
    let dump = dump_source(
        r#"
incipit {
    sit textus nuntius ← "Ave Roma"
    nota nuntius.accipe(0)
}
"#,
    );

    assert!(
        dump.contains("runtime collection index"),
        "textus.accipe must lower to the collection Index intrinsic: {dump}"
    );
    assert!(
        !dump.contains("method call before runtime/provider MIR lowering"),
        "textus.accipe must not fall through to the deferred method-call diagnostic: {dump}"
    );
    assert!(dump.contains("return"), "lowering must reach return: {dump}");
}

#[test]
fn edge_empty_text_length_lowers_to_collection_length() {
    let dump = dump_source(
        r#"
incipit {
    sit _ len ← "".longitudo()
    nota len
}
"#,
    );

    assert!(
        dump.contains("runtime collection length(const string sym#"),
        "empty string len must lower to collection length on const: {dump}"
    );
    assert!(dump.contains("return"), "lowering must reach return: {dump}");
    assert!(!dump.contains("method call before runtime/provider MIR lowering"), "{dump}");
}

#[test]
fn lowers_numeric_runtime_methods_to_intrinsics() {
    let dump = dump_source(
        r"
incipit {
    sit signatus n ← -7
    nota n.abs()
    nota n.sign()
    nota n.minimus(3)
    nota n.maximus(3)

    sit fractus f ← -3.75
    nota f.abs()
    nota f.sign()
    nota f.minimus(2.5)
    nota f.maximus(2.5)
    nota f.approximata(3.8, 0.1)
    nota f.round()
    nota f.floor()
    nota f.ceiling()
    nota f.truncate()
}
",
    );

    assert!(dump.contains("runtime collection absolute"));
    assert!(dump.contains("runtime collection signum"));
    assert!(dump.contains("runtime collection minimum"));
    assert!(dump.contains("runtime collection maximum"));
    assert!(dump.contains("runtime collection approximate"));
    assert!(dump.contains("runtime collection round"));
    assert!(dump.contains("runtime collection floor"));
    assert!(dump.contains("runtime collection ceiling"));
    assert!(dump.contains("runtime collection truncate"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn float_rounding_methods_and_glyphs_lower_to_matching_operations() {
    for (method, glyph, operation) in [
        ("f.round()", Some("⌊f⌉"), "round"),
        ("f.floor()", Some("⌊f⌋"), "floor"),
        ("f.ceiling()", Some("⌈f⌉"), "ceiling"),
        ("f.truncate()", None, "truncate"),
    ] {
        for expression in std::iter::once(method).chain(glyph) {
            let source = format!("incipit {{ sit fractus f ← -3.75 nota {expression} }}");
            let dump = dump_source(&source);
            for candidate in ["round", "floor", "ceiling", "truncate"] {
                let needle = format!("runtime collection {candidate}");
                assert_eq!(dump.contains(&needle), candidate == operation, "{expression}: {dump}");
            }
            assert!(!dump.contains("method call before runtime/provider MIR lowering"), "{dump}");
        }
    }
}

#[test]
fn lowers_power_to_exponentiation_identity() {
    // `power` is a CodegenOnly numeric registry row (no `MirCollectionOp`
    // surface). Float receivers lower to IEEE 754 `pow` (operator ruling
    // 2026-09-24) composed from existing MIR ops — special-case branches, an
    // exact squaring path, and `(y · ln(x)).exp()` — no new MIR op. Regression for the PKG001
    // "method call before runtime/provider MIR lowering" the gradus nn.fab
    // `_exponens` (`(2.718281828459045 ∷ f32).power(x)`) tripped on the
    // PML4 FMIR lane (fails on revert of the `lower_potentia` arm).
    let source = r"
functio _exponens(f32 x) → f32 ⇥ textus {
    redde (2.718281828459045 ∷ f32).power(x)
}
";
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("the IEEE pow MIR must validate (special-case/power/join blocks reachable)");
    let dump = dump_program(lowered.validated.program());
    assert!(
        !dump.contains("method call before runtime/provider MIR lowering"),
        "potentia must not trip the unsupported-method fallthrough: {dump}"
    );
    assert!(
        dump.contains("log ") && dump.contains("exp "),
        "the exponentiation identity (exp(exp·ln(base))) must compose from MIR unary ops: {dump}"
    );
    assert!(dump.contains("branch "), "the IEEE special-case branches must appear: {dump}");
}

#[test]
fn routed_u32_case_builds_device_program() {
    let case = include_str!(
        "../../../../corpus/behavior/device-programs/unmasked-runtime-sized-routed-u32-matrix-product/main.fab"
    );
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("+++ text stdout")
        .unwrap()
        .0;
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let unit =
        crate::driver::analyze_source(&session, "routed.fab", source, AnalyzeRequest::default()).expect("analysis");
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering");
    let routed = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| {
            function
                .name
                .is_some_and(|name| lowered.interner.resolve(name) == "routed_matmul")
        })
        .expect("routed_matmul MIR function");
    let (program, _) = radix_kir_lower::device_program::build_device_program(
        &lowered.validated,
        &lowered.interner,
        &radix_mir::device::MirCompanionMap::default(),
        None,
        radix_kir_lower::device_program::DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
    )
    .expect("device program");
    assert!(
        program
            .kernels
            .iter()
            .any(|kernel| kernel.function == routed.id),
        "device program must contain routed_matmul: {:?}",
        program.kernels
    );
}

#[test]
fn production_named_public_kernel_metadata_reaches_device_program_selection() {
    let unit = analyze(
        r"
@ nucleum
@ publica
functio publica_entry(f32 value) → f32 {
    redde value
}

@ nucleum
functio privata_helper(f32 value) → f32 {
    redde value
}
",
    );
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
    let (program, _semantics) = radix_kir_lower::device_program::build_device_program(
        &lowered.validated,
        &lowered.interner,
        &radix_mir::device::MirCompanionMap::default(),
        None,
        radix_kir_lower::device_program::DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
    )
    .expect("device-program admission succeeds");

    assert_eq!(program.kernels.len(), 1, "only the public named kernel is admitted");
    let admitted = &program.kernels[0];
    // ca2499dc-3.1: the admitted entry carries the compiler-owned `k<id>`
    // spelling; the source name survives only as decoration.
    assert_eq!(
        admitted.entry, "k0",
        "the public named kernel is the selected entry under its k<id> name"
    );
}

#[test]
fn lowers_map_callback_to_result_element_type() {
    let dump = dump_source(
        r#"functio labels(lista<signatus> xs) → lista<textus> {
  redde xs.mappata(functio (signatus x) → textus ∴ "§"(x))
}"#,
    );

    assert!(dump.contains("function f1 -> ty#0"));
    assert!(dump.contains("call f1"));
    assert!(dump.contains("runtime collection append"));
}

#[test]
fn lowers_captured_collection_callback_environment() {
    let dump = dump_source(
        r"functio scale(lista<signatus> xs, signatus factor) → lista<signatus> {
  redde xs.mappata(functio (signatus x) ∴ x * factor)
}",
    );

    assert!(dump.contains("construct closure_env env"), "{dump}");
    assert!(dump.contains("call closure f"), "{dump}");
    assert!(dump.contains(".env"), "{dump}");
    assert!(!dump.contains("path that does not resolve to a local value"), "{dump}");
}

#[test]
fn lowers_list_reduce_with_synthetic_reducer() {
    let dump = dump_source(
        r"functio total(lista<signatus> xs) → signatus {
  redde xs.reducta(functio (signatus acc, signatus x) ∴ acc + x, 0)
}",
    );

    assert!(dump.contains("runtime collection length"));
    assert!(dump.contains("function f1"));
    assert!(dump.contains("call f1"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
    assert!(!dump.contains("path that does not resolve to a local value"));
}

#[test]
fn lowers_list_cumulate_with_synthetic_reducer() {
    let dump = dump_source(
        r"functio prefixes(lista<signatus> xs) → lista<signatus> {
  redde xs.cumulata(functio (signatus acc, signatus x) ∴ acc + x, 0)
}",
    );

    assert!(dump.contains("runtime collection length"));
    assert!(dump.contains("runtime collection append"));
    assert!(dump.contains("function f1"));
    assert!(dump.contains("call f1"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
    assert!(!dump.contains("path that does not resolve to a local value"));
}

#[test]
fn collection_callback_errors_do_not_publish_synthetic_functions() {
    use crate::hir::{DefId, HirExpression, HirExpressionKind, HirId, HirParam, HirParamMode};
    use crate::lexer::{Span, Symbol};
    use crate::semantic::{Primitive, TypeTable};

    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let list = types.array(numerus);
    let span = Span::default();
    let mut builder = FunctionBuilder::new(&types);
    builder.add_param(DefId(0), Symbol(0), list, crate::hir::HirParamMode::Owned, span);

    let receiver = HirExpression { id: HirId(0), kind: HirExpressionKind::Path(DefId(0)), ty: Some(list), span };
    let callback_body = unsupported_range_expr(numerus, span, 1);
    let closure = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Closure(
            vec![HirParam {
                def_id: DefId(1),
                name: Symbol(1),
                ty: numerus,
                mode: HirParamMode::Owned,
                optional: false,
                sponte: false,
                default: None,
                span,
            }],
            Some(numerus),
            None,
            Box::new(callback_body),
        ),
        ty: None,
        span,
    };
    let expr = HirExpression { id: HirId(5), kind: HirExpressionKind::Empty, ty: Some(list), span };

    assert!(builder.lower_mappata(&receiver, &closure, &expr).is_none());
    assert_eq!(builder.take_synthetic_functions().len(), 0);
    assert_eq!(builder.errors.len(), 1);
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_verte_cast_before_aggregate_mir_lowering_not_yet"
    );
}

#[test]
fn rejects_assignment_targets_that_are_not_places() {
    use crate::hir::{DefId, HirExpression, HirExpressionKind, HirId, HirLiteral};
    use crate::lexer::Symbol;
    use crate::semantic::{Primitive, TypeTable};

    let types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let span = crate::lexer::Span::default();
    let mut builder = FunctionBuilder::new(&types);
    builder.add_param(DefId(0), Symbol(0), numerus, crate::hir::HirParamMode::Owned, span);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);

    let path = HirExpression { id: HirId(0), kind: HirExpressionKind::Path(DefId(0)), ty: Some(numerus), span };
    let one =
        HirExpression { id: HirId(1), kind: HirExpressionKind::Literal(HirLiteral::Int(1)), ty: Some(numerus), span };
    let lhs = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Binary(crate::hir::HirBinOp::Add, Box::new(path), Box::new(one)),
        ty: Some(numerus),
        span,
    };
    let rhs =
        HirExpression { id: HirId(3), kind: HirExpressionKind::Literal(HirLiteral::Int(2)), ty: Some(numerus), span };
    let assignment = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Assign(Box::new(lhs), Box::new(rhs)),
        ty: Some(numerus),
        span,
    };

    assert!(builder.lower_assignment_expr(&assignment).is_none());
    assert!(builder.blocks[0].statements.is_empty());
    assert_eq!(builder.errors.len(), 1);
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_assignment_target_that_is_not_an_addressable_place_not_yet"
    );
}

#[test]
fn function_builder_hir_visitor_lowers_statement_blocks() {
    use crate::hir::{HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirStatement, HirStatementKind};
    use crate::semantic::{Primitive, TypeTable};

    let types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let span = crate::lexer::Span::default();
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);

    let block = HirBlock {
        statements: vec![HirStatement {
            id: HirId(0),
            kind: HirStatementKind::Return(Some(HirExpression {
                id: HirId(1),
                kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
                ty: Some(numerus),
                span,
            })),
            span,
        }],
        expr: None,
        span,
        ..Default::default()
    };

    <FunctionBuilder as HirVisitor>::visit_block(&mut builder, &block);

    assert!(builder.errors.is_empty());
    assert_eq!(builder.temps.len(), 1);
    assert_eq!(builder.blocks[0].statements.len(), 1);
    assert!(matches!(
        builder.blocks[0]
            .terminator
            .as_ref()
            .map(|terminator| &terminator.kind),
        Some(MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))))
    ));
}

#[test]
fn function_builder_expr_visitor_emits_value_mir() {
    use crate::hir::{HirBinOp, HirExpression, HirExpressionKind, HirId, HirLiteral};
    use crate::mir::MirPlaceBase;
    use crate::semantic::{Primitive, TypeTable};

    let types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let span = crate::lexer::Span::default();
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);

    let lhs =
        HirExpression { id: HirId(0), kind: HirExpressionKind::Literal(HirLiteral::Int(1)), ty: Some(numerus), span };
    let rhs =
        HirExpression { id: HirId(1), kind: HirExpressionKind::Literal(HirLiteral::Int(2)), ty: Some(numerus), span };
    let expr = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Binary(HirBinOp::Add, Box::new(lhs), Box::new(rhs)),
        ty: Some(numerus),
        span,
    };

    let operand = <FunctionBuilder as HirExpressionLoweringVisitor>::lower_expr_value(&mut builder, &expr);

    assert_eq!(operand, Some(MirOperand::Temp(MirTempId(0))));
    assert!(builder.errors.is_empty());
    assert_eq!(builder.temps.len(), 1);
    assert!(matches!(
        builder.blocks[0].statements.first().map(|stmt| &stmt.kind),
        Some(MirStatementKind::Assign { place: MirPlace { base: MirPlaceBase::Temp(MirTempId(0)), .. }, value })
            if matches!(value.kind, MirValueKind::Binary { op: MirBinOp::Add, .. })
    ));
}

#[test]
fn lowers_do_catch_handler_error_message_projection() {
    let dump = dump_source(
        r#"
incipit {
    fac {
        iace "simulated failure"
    } cape err {
        nota "Caught error: §"(err.nuntius)
    }
}
"#,
    );
    assert!(dump.contains("_0 = %0: ty#0\n    goto bb1"));
    assert!(dump.contains("runtime diagnostic nota"));
    assert!(!dump.contains("field sym#"));
}

#[test]
fn const_deferred_local_declares_without_zero_init() {
    let dump = dump_source(
        r"
functio scale(bivalens compact, signatus base) → signatus {
    sit signatus factor
    si compact { factor ← 10 } secus { factor ← 100 }
    redde base * factor
}
",
    );
    assert!(dump.contains("let _"));
    assert!(!dump.contains("_0 = const signed 0"));
}

#[test]
fn lowers_optional_struct_field_with_type_zero() {
    let source = r#"
genus User {
    varia textus name
    varia textus email sponte
}
incipit {
    sit User u ← User { name = "Ada" }
    nota u.name
}
"#;
    let mut unit = analyze(source);
    let name_field = unit.interner.intern("name");
    let email_field = unit.interner.intern("email");
    let ada = unit.interner.intern("Ada");
    let program = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .map(|lowered| lowered.validated.into_parts().0)
        .expect("MIR lowering succeeds");

    let fields = program
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.statements)
        .find_map(|statement| match &statement.kind {
            MirStatementKind::Construct { aggregate, .. } if matches!(aggregate.kind, MirAggregateKind::Struct(_)) => {
                match &aggregate.fields {
                    MirAggregateFields::Named(named) => Some(named.as_slice()),
                    _ => None,
                }
            }
            _ => None,
        })
        .expect("struct literal lowers to construct struct");

    assert_eq!(fields.len(), 2, "expected explicit name plus sponte email fill");

    let name = fields
        .iter()
        .find(|field| field.name == name_field)
        .expect("name field present in struct construct");
    let email = fields
        .iter()
        .find(|field| field.name == email_field)
        .expect("email sponte field present in struct construct");

    assert_eq!(
        name.value,
        MirOperand::Constant(MirConstant::String(ada)),
        "provided name literal must lower unchanged"
    );
    assert_eq!(
        email.value,
        MirOperand::Constant(MirConstant::Nil),
        "omitted sponte email must receive nihil"
    );
}

#[test]
fn lowers_multi_arm_nullable_optional_struct_field_to_nil_zero() {
    let source = r#"
genus User {
    varia textus name
    varia textus ∪ signatus ∪ nihil tag sponte
}
incipit {
    sit User u ← User { name = "Ada" }
    nota u.name
}
"#;
    let mut unit = analyze(source);
    let tag_field = unit.interner.intern("tag");
    let program = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .map(|lowered| lowered.validated.into_parts().0)
        .expect("MIR lowering succeeds");

    let fields = program
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.statements)
        .find_map(|statement| match &statement.kind {
            MirStatementKind::Construct { aggregate, .. } if matches!(aggregate.kind, MirAggregateKind::Struct(_)) => {
                match &aggregate.fields {
                    MirAggregateFields::Named(named) => Some(named.as_slice()),
                    _ => None,
                }
            }
            _ => None,
        })
        .expect("struct literal lowers to construct struct");

    let tag = fields
        .iter()
        .find(|field| field.name == tag_field)
        .expect("tag sponte field present in struct construct");

    assert_eq!(
        tag.value,
        MirOperand::Constant(MirConstant::Nil),
        "multi-arm unions that include nihil keep the MIR zero-init policy"
    );
}

#[test]
fn lowers_optional_prefix_before_defaulted_param() {
    let dump = dump_source(
        r"
functio f(textus ∪ nihil a vel nulla, signatus b vel 1) → signatus {
    redde b
}
incipit {
    nota f()
}
",
    );
    assert!(dump.contains("const nil"));
    assert!(dump.contains("const signed 1"));
}

#[test]
// ===========================================================================
// Section J: Closures, callable values, captured environments
// ===========================================================================

fn lowers_callable_closure_values_and_indirect_calls() {
    let dump = dump_source(
        r"incipit {
  sit _ duplica ← functio (signatus x) ∴ x * 2
  nota duplica(5)
}",
    );
    assert!(dump.contains("const function"));
    assert!(dump.contains("%0 = const function f1"), "{dump}");
    assert!(dump.contains("_0 = %0"), "{dump}");
    assert!(dump.contains("call _0(const signed 5)"));
    assert!(!dump.contains("closures before callable-value MIR lowering"));
    assert!(!dump.contains("indirect calls before callable-value MIR lowering"));
}

#[test]
fn lowers_captured_closure_environment_layout() {
    let dump = dump_source(
        r"incipit {
  sit _ base ← 10
  sit _ adde ← functio (signatus x) ∴ x + base
  nota adde(5)
}",
    );
    assert!(dump.contains("construct closure_env env"), "{dump}");
    assert!(dump.contains("closure f"), "{dump}");
    assert!(dump.contains(".env"), "{dump}");
    assert!(dump.contains("call closure f"), "{dump}");
    assert!(dump.contains("env env1 via %0(const signed 5)"), "{dump}");
    assert!(!dump.contains("path that does not resolve to a local value"), "{dump}");
}

#[test]
fn lowers_failable_captured_closure_call_to_try_call() {
    let dump = dump_source(
        r"incipit {
  sit _ base ← 10
  sit _ adde ← functio (signatus x) → signatus ⇥ textus ∴ x + base
  fac {
    sit _ value ← adde(5)
    nota value
  }
  cape err {
    nota err
  }
}",
    );
    assert!(dump.contains("call closure f"), "{dump}");
    assert!(dump.contains("try_call closure f"), "{dump}");
    assert!(dump.contains("error"), "{dump}");
}

#[test]
fn validates_captured_closure_callee_environment_function_match() {
    let unit = analyze(
        r"incipit {
  sit _ base ← 10
  sit _ adde ← functio (signatus x) ∴ x + base
  nota adde(5)
}",
    );
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
    let mut corrupted_context = lowered.validated.validation().clone();
    let environment_id = corrupted_context
        .closure_environments
        .keys()
        .next()
        .copied()
        .expect("captured closure environment recorded");
    corrupted_context
        .closure_environments
        .get_mut(&environment_id)
        .expect("captured closure environment metadata")
        .function = MirFunctionId(999);

    let errors =
        validate_program(lowered.validated.program(), &corrupted_context).expect_err("corrupt closure metadata fails");
    assert!(
        errors
            .iter()
            .any(|error| error.issue == "mir_validation_closure_callee_function_does_not_match_environment_metadata"),
        "{errors:#?}"
    );
}

#[test]
fn lowers_nested_captured_closure_environment_layout() {
    let dump = dump_source(
        r"incipit {
  sit _ base ← 10
  sit _ maker ← functio (signatus y) ∴ functio (signatus z) ∴ z + y + base
  sit _ adde ← maker(2)
  nota adde(5)
}",
    );
    assert!(dump.matches("construct closure_env env").count() >= 2, "{dump}");
    assert!(dump.contains(".env"), "{dump}");
    assert!(dump.contains("call closure f"), "{dump}");
    assert!(dump.contains("env env1 via %0(const signed 2)"), "{dump}");
    assert!(dump.contains("call _2(const signed 5)"), "{dump}");
    assert!(!dump.contains("path that does not resolve to a local value"), "{dump}");
}

#[test]
fn rejects_legacy_typed_call_statement_for_mir() {
    let result = crate::driver::compile(
        &crate::Session::new(crate::Config::default().with_latin_locale()),
        "legacy-ad.fab",
        r#"incipit {
  ad "fasciculus:lege" ("salve.txt") → textus textus ⇥ textus {
    nota textus
  }
}"#,
        ModuleCompileRequest::default(),
    );
    assert!(
        !result.success(),
        "legacy typed ad statement should fail parse: {:?}",
        result.diagnostics
    );
}

#[test]
fn lowers_yield_yield_in_cursor_function() {
    let dump = dump_source(
        r"functio stream() fiunt → signatus {
  cede 1
  cede 2
}
incipit {
  nota stream()
}",
    );
    assert!(dump.contains("runtime cede"));
    assert!(!dump.contains("cede before async MIR lowering"));
}

#[test]
fn lowers_function_typed_class_field_call_as_value_callee() {
    let dump = dump_source(
        r"genus H {
  varia (signatus) → signatus f
}
incipit {
  sit _ h ← H { f = functio (signatus x) ∴ x + 100 }
  nota h.f(1)
  sit _ g ← h.f
  nota g(2)
}",
    );
    assert!(
        !dump.contains("method call before runtime/provider MIR lowering"),
        "a function-typed genus field call lowers as a value call:\n{dump}"
    );
    assert!(dump.contains("const signed 1"), "both call arguments lower:\n{dump}");
    assert!(dump.contains("const signed 2"), "both call arguments lower:\n{dump}");
    assert!(dump.contains("call "), "the value call is emitted:\n{dump}");
}

#[test]
fn arrowless_do_closure_head_lowers_without_return_clause() {
    let dump = dump_source(
        r"incipit {
  sit (signatus) → vacuum p ← functio (signatus n) { nota n }
  p(5)
  varia signatus total ← 0
  sit (signatus) → vacuum adde ← functio (signatus n) { total ← total + n }
  adde(21)
  nota total
}",
    );
    assert!(
        dump.contains("const function f"),
        "the capture-free closure constant lowers:\n{dump}"
    );
    assert!(
        dump.contains("construct closure_env env"),
        "the capturing closure lowers:\n{dump}"
    );
    assert!(dump.contains("call closure f"), "the capturing closure call lowers:\n{dump}");
    assert!(dump.contains("const signed 21"), "the argument literal lowers:\n{dump}");
}
