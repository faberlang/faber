use super::*;
use crate::PassConfig;
use crate::file_interface::{
    FileExport, FileExportKind, FileInterface, InterfaceCallable, InterfaceCallableParam,
    InterfaceParam, InterfaceTypeParamConstraint, InterfaceTypeSnapshot,
};
use crate::passes::visibility_annotation::VisibilityTier;
use crate::test_support::{analyze_source_for_target_la, analyze_source_with_config_la};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirExpression, HirExpressionKind, HirItemKind};
use radix_syntax::GenericParamKind;
use radix_target::Target;
use std::collections::BTreeMap;

fn function_names(hir: &HirModule, interner: &Interner) -> Vec<String> {
    hir.items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Function(function) => Some(interner.resolve(function.name).to_owned()),
            _ => None,
        })
        .collect()
}

fn collect_direct_callees(hir: &HirModule, interner: &Interner) -> Vec<String> {
    struct Visitor<'a> {
        hir: &'a HirModule,
        interner: &'a Interner,
        callees: Vec<String>,
    }
    impl HirVisitor for Visitor<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Call(callee, _, _, _) = &expr.kind
                && let HirExpressionKind::Path(def_id) = callee.kind
                && let Some(name) = self.hir.items.iter().find_map(|item| {
                    (item.def_id == def_id)
                        .then(|| match &item.kind {
                            HirItemKind::Function(func) => {
                                Some(self.interner.resolve(func.name).to_owned())
                            }
                            _ => None,
                        })
                        .flatten()
                })
            {
                self.callees.push(name);
            }
            walk_expr(self, expr);
        }
    }
    let mut visitor = Visitor {
        hir,
        interner,
        callees: Vec::new(),
    };
    visitor.visit_program(hir);
    visitor.callees
}

#[test]
fn f32_and_f64_call_sites_materialize_named_clones_and_remove_template() {
    let mut fixture = analyze_source_for_target_la(
        r#"
functio scale<fractus F>(F x, F factor) → F {
    redde x * factor
}

incipit {
    sit f32 a ← 1.5
    sit f32 fa ← 1.5
    sit f64 b ← 2.5
    sit f64 fb ← 1.5
    nota scale(a, fa)
    nota scale(b, fb)
}
"#,
        Target::HirRust,
    );
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let mut hir = fixture.hir.take().expect("typed HIR");
    let mut lanes = fixture.radix_lanes.clone();
    let mut types = fixture.types.clone();
    let mut interner = fixture.interner.clone();

    let report = specialize(
        &mut hir,
        &fixture.resolver,
        &mut lanes,
        &mut types,
        &mut interner,
    )
    .expect("numeric_specialize succeeds");

    assert_eq!(report.instances.len(), 2);
    let names = function_names(&hir, &interner);
    assert!(names.contains(&"scale__f32".to_owned()), "names: {names:?}");
    assert!(names.contains(&"scale__f64".to_owned()), "names: {names:?}");
    assert!(
        !names.contains(&"scale".to_owned()),
        "template removed: {names:?}"
    );
    for (_, def_id) in &report.instance_defs {
        assert_ne!(
            lanes.lane_for(*def_id),
            Some(crate::RadixLane::Air),
            "float clones must not be placed on AIR lane"
        );
    }
    let callees = collect_direct_callees(&hir, &interner);
    assert_eq!(
        callees,
        vec!["scale__f32".to_owned(), "scale__f64".to_owned()]
    );
}

#[test]
fn explicit_f64_call_materializes_f64_instance() {
    let mut fixture = analyze_source_for_target_la(
        r#"
functio scale<fractus F>(F x, F factor) → F {
    redde x * factor
}

incipit {
    nota scale<f64>(1.5, 2.5)
}
"#,
        Target::HirRust,
    );
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let mut hir = fixture.hir.take().expect("typed HIR");
    let mut lanes = fixture.radix_lanes.clone();
    let mut types = fixture.types.clone();
    let mut interner = fixture.interner.clone();

    specialize(
        &mut hir,
        &fixture.resolver,
        &mut lanes,
        &mut types,
        &mut interner,
    )
    .expect("numeric_specialize succeeds");

    let names = function_names(&hir, &interner);
    assert_eq!(names, vec!["scale__f64".to_owned()]);
}

#[test]
fn nested_generic_to_generic_call_specializes_both_and_removes_both_templates() {
    let mut fixture = analyze_source_for_target_la(
        r#"
functio inner<fractus F>(F x) → F {
    redde x + 1.0
}

functio outer<fractus F>(F x) → F {
    redde inner(x)
}

incipit {
    sit f32 a ← 1.5
    nota outer(a)
}
"#,
        Target::HirRust,
    );
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let mut hir = fixture.hir.take().expect("typed HIR");
    let mut lanes = fixture.radix_lanes.clone();
    let mut types = fixture.types.clone();
    let mut interner = fixture.interner.clone();

    let report = specialize(
        &mut hir,
        &fixture.resolver,
        &mut lanes,
        &mut types,
        &mut interner,
    )
    .expect("numeric_specialize succeeds");

    assert_eq!(report.instances.len(), 2);
    let names = function_names(&hir, &interner);
    assert!(names.contains(&"outer__f32".to_owned()), "names: {names:?}");
    assert!(names.contains(&"inner__f32".to_owned()), "names: {names:?}");
    assert!(!names.contains(&"outer".to_owned()), "names: {names:?}");
    assert!(!names.contains(&"inner".to_owned()), "names: {names:?}");
    let callees = collect_direct_callees(&hir, &interner);
    assert!(
        callees.contains(&"outer__f32".to_owned()),
        "callees: {callees:?}"
    );
    assert!(
        callees.contains(&"inner__f32".to_owned()),
        "callees: {callees:?}"
    );
    assert!(
        !callees.contains(&"outer".to_owned()),
        "callees: {callees:?}"
    );
    assert!(
        !callees.contains(&"inner".to_owned()),
        "callees: {callees:?}"
    );
}

#[test]
fn template_referenced_by_symbolic_kernel_call_is_kept() {
    let mut fixture = analyze_source_for_target_la(
        r#"
@ publica
@ nucleum
functio helper<fractus F>(F x) → F {
    redde x
}

@ nucleum
functio kern<fractus F>(F v) → F {
    redde helper(v)
}

incipit {
    sit f32 a ← 1.5
    nota helper(a)
}
"#,
        Target::HirRust,
    );
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let mut hir = fixture.hir.take().expect("typed HIR");
    let mut lanes = fixture.radix_lanes.clone();
    let mut types = fixture.types.clone();
    let mut interner = fixture.interner.clone();

    specialize(
        &mut hir,
        &fixture.resolver,
        &mut lanes,
        &mut types,
        &mut interner,
    )
    .expect("numeric_specialize succeeds");

    let names = function_names(&hir, &interner);
    // `helper` is a kernel, so its f32 host launch specializes at MIR
    // lowering (see float_generic_kernel_test), not in this HIR pass; what
    // this pass must do is keep the template that the symbolic kernel call
    // references.
    assert!(
        names.contains(&"helper".to_owned()),
        "template with symbolic kernel caller must be kept: {names:?}"
    );
    assert!(names.contains(&"kern".to_owned()), "names: {names:?}");
}

fn float_scale_interface() -> FileInterface {
    let mut interface = FileInterface::new();
    let param_f = InterfaceTypeSnapshot::Param("F".to_owned());
    interface.insert(FileExport {
        name: "scale".to_owned(),
        kind: FileExportKind::Function(InterfaceCallable {
            mutates_receiver: Some(false),
            type_params: vec![InterfaceCallableParam {
                domain: None,
                name: "F".to_owned(),
                kind: GenericParamKind::Type,
                constraint: InterfaceTypeParamConstraint::Float,
                default: None,
            }],
            params: vec![
                InterfaceParam {
                    ty: param_f.clone(),
                    mode: crate::SemanticParamMode::Owned,
                    optional: false,
                    sponte: false,
                    axis: false,
                },
                InterfaceParam {
                    ty: param_f.clone(),
                    mode: crate::SemanticParamMode::Owned,
                    optional: false,
                    sponte: false,
                    axis: false,
                },
            ],
            ret: Box::new(param_f),
            err: None,
            is_async: false,
            is_generator: false,
            tensor_edge_policy_requirements: Vec::new(),
            eligibility: None,
            device: None,
            is_free: false,
            is_pure: false,
            is_readonly: false,
        }),
    });
    interface
}

#[test]
fn cross_module_namespace_call_to_float_generic_function_is_refused() {
    let interface = float_scale_interface();
    let mut config = PassConfig::base();
    config.target = Target::HirRust;
    config.namespace_exports = BTreeMap::from([(
        "lib".to_owned(),
        BTreeMap::from([("scale".to_owned(), VisibilityTier::Publica)]),
    )]);
    config.file_interfaces = BTreeMap::from([
        ("lib".to_owned(), interface.clone()),
        ("./lib".to_owned(), interface),
    ]);

    let mut fixture = analyze_source_with_config_la(
        r#"importa ex "./lib" lib

incipit {
    sit f32 a ← 1.5
    nota lib.scale(a, a)
}
"#,
        config,
    );
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let mut hir = fixture.hir.take().expect("typed HIR");
    let mut lanes = fixture.radix_lanes.clone();
    let mut types = fixture.types.clone();
    let mut interner = fixture.interner.clone();

    let errors = specialize(
        &mut hir,
        &fixture.resolver,
        &mut lanes,
        &mut types,
        &mut interner,
    )
    .expect_err("cross-module call must be refused");

    assert_eq!(errors.len(), 1, "errors: {errors:?}");
    assert_eq!(errors[0].kind, SemanticErrorKind::OperandTypesInvalid);
    assert_eq!(
        errors[0].issue(),
        Some("numeric_param_cross_module_unspecialized")
    );
}

#[test]
fn cross_module_selective_import_call_to_float_generic_function_is_refused() {
    let interface = float_scale_interface();
    let mut config = PassConfig::base();
    config.target = Target::HirRust;
    config.file_interfaces = BTreeMap::from([("./lib".to_owned(), interface)]);

    let mut fixture = analyze_source_with_config_la(
        r#"importa ex "./lib" fixum scale

incipit {
    sit f32 a ← 1.5
    nota scale(a, a)
}
"#,
        config,
    );
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let mut hir = fixture.hir.take().expect("typed HIR");
    let mut lanes = fixture.radix_lanes.clone();
    let mut types = fixture.types.clone();
    let mut interner = fixture.interner.clone();

    let errors = specialize(
        &mut hir,
        &fixture.resolver,
        &mut lanes,
        &mut types,
        &mut interner,
    )
    .expect_err("cross-module selective import call must be refused");

    assert_eq!(errors.len(), 1, "errors: {errors:?}");
    assert_eq!(errors[0].kind, SemanticErrorKind::OperandTypesInvalid);
    assert_eq!(
        errors[0].issue(),
        Some("numeric_param_cross_module_unspecialized")
    );
}

#[test]
fn signed_and_unsigned_instances_use_exact_arithmetic_envelopes() {
    let mut fixture = analyze_source_for_target_la(
        r#"
functio roundtrip_signed<signatus I>(I a) → I {
    redde (a + 100) - 100
}

functio roundtrip_unsigned<insignatus U>(U a) → U {
    redde (a + 100) - 100
}

incipit {
    sit i32 si ← 5 ↦ i32
    sit i64 sl ← 5 ↦ i64
    sit u32 ui ← 5 ↦ u32
    sit u64 ul ← 5 ↦ u64
    nota roundtrip_signed(si)
    nota roundtrip_signed(sl)
    nota roundtrip_unsigned(ui)
    nota roundtrip_unsigned(ul)
}
"#,
        Target::HirRust,
    );
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let mut hir = fixture.hir.take().expect("typed HIR");
    let mut lanes = fixture.radix_lanes.clone();
    let mut types = fixture.types.clone();
    let mut interner = fixture.interner.clone();

    let report = specialize(
        &mut hir,
        &fixture.resolver,
        &mut lanes,
        &mut types,
        &mut interner,
    )
    .expect("numeric_specialize succeeds");

    assert_eq!(report.instances.len(), 4);
    let names = function_names(&hir, &interner);
    for expected in [
        "roundtrip_signed__i32",
        "roundtrip_signed__i64",
        "roundtrip_unsigned__u32",
        "roundtrip_unsigned__u64",
    ] {
        assert!(names.contains(&expected.to_owned()), "names: {names:?}");
    }
    assert!(
        !names.contains(&"roundtrip_signed".to_owned()),
        "template removed: {names:?}"
    );
    assert!(
        !names.contains(&"roundtrip_unsigned".to_owned()),
        "template removed: {names:?}"
    );

    let find_binary_types = |fn_name: &str| -> Vec<radix_types::Type> {
        let func = hir
            .items
            .iter()
            .find_map(|item| match &item.kind {
                HirItemKind::Function(func) if interner.resolve(func.name) == fn_name => {
                    Some(func.as_ref())
                }
                _ => None,
            })
            .expect("specialized function");
        struct BinaryTypes<'a> {
            types: &'a TypeTable,
            found: Vec<radix_types::Type>,
        }
        impl HirVisitor for BinaryTypes<'_> {
            fn visit_expr(&mut self, expr: &HirExpression) {
                if matches!(expr.kind, HirExpressionKind::Binary(..))
                    && let Some(ty) = expr.ty
                {
                    self.found.push(self.types.get(ty).clone());
                }
                walk_expr(self, expr);
            }
        }
        let mut visitor = BinaryTypes {
            types: &types,
            found: Vec::new(),
        };
        visitor.visit_function(func);
        visitor.found
    };

    let int_ty = radix_types::Type::Primitive(radix_types::Primitive::Int);
    let inf_ty = radix_types::Type::SizedNumeric(
        radix_types::Primitive::Int,
        radix_types::NumericWidth::Inf,
    );
    assert_eq!(
        find_binary_types("roundtrip_signed__i32"),
        vec![int_ty.clone(), int_ty.clone()]
    );
    assert_eq!(
        find_binary_types("roundtrip_signed__i64"),
        vec![int_ty.clone(), int_ty.clone()]
    );
    assert_eq!(
        find_binary_types("roundtrip_unsigned__u32"),
        vec![int_ty.clone(), int_ty]
    );
    assert_eq!(
        find_binary_types("roundtrip_unsigned__u64"),
        vec![inf_ty.clone(), inf_ty]
    );
}

#[test]
fn word_generic_host_function_specializes_to_w8_and_w2() {
    let mut fixture = analyze_source_for_target_la(
        r#"
functio id<verbum W>(W x) → W {
    redde x
}

functio caller(w8 a, w2 b) → vacuum {
    sit w8 r1 ← id(a)
    sit w2 r2 ← id(b)
    tacet
}
"#,
        Target::HirRust,
    );
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let mut hir = fixture.hir.take().expect("typed HIR");
    let mut lanes = fixture.radix_lanes.clone();
    let mut types = fixture.types.clone();
    let mut interner = fixture.interner.clone();

    let report = super::specialize(
        &mut hir,
        &fixture.resolver,
        &mut lanes,
        &mut types,
        &mut interner,
    )
    .expect("specialize");
    assert_eq!(report.instance_defs.len(), 2);

    let names = function_names(&hir, &interner);
    assert!(names.contains(&"id__w8".to_owned()), "names: {names:?}");
    assert!(names.contains(&"id__w2".to_owned()), "names: {names:?}");
    assert!(
        !names.contains(&"id".to_owned()),
        "template should be removed: {names:?}"
    );
}

#[test]
fn word_generic_conversion_width_mismatch_refused_at_specialization() {
    let mut fixture = analyze_source_for_target_la(
        r#"
functio to_u32<verbum W>(W x) → u32 {
    redde x ↦ u32
}

functio caller(w4 a) → u32 {
    redde to_u32(a)
}
"#,
        Target::HirRust,
    );
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let mut hir = fixture.hir.take().expect("typed HIR");
    let mut lanes = fixture.radix_lanes.clone();
    let mut types = fixture.types.clone();
    let mut interner = fixture.interner.clone();

    let errors = super::specialize(
        &mut hir,
        &fixture.resolver,
        &mut lanes,
        &mut types,
        &mut interner,
    )
    .expect_err("w4 -> u32 must fail at specialization");
    assert!(
        errors.iter().any(|err| {
            err.args
                .iter()
                .any(|arg| arg.name == "issue" && arg.value == "bits_conversion_width_mismatch")
        }),
        "expected bits_conversion_width_mismatch, got: {errors:?}"
    );
}

#[test]
fn page_generic_host_function_specializes_to_p1_and_p4() {
    let mut fixture = analyze_source_for_target_la(
        r#"
functio first_word<pagina P>(de P buf) → w32 {
    redde buf[0]
}

functio caller(de p1 a, de p4 b) → w32 {
    sit w32 r1 ← first_word(a)
    sit w32 r2 ← first_word(b)
    redde r1 ⊻ r2
}
"#,
        Target::HirRust,
    );
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let mut hir = fixture.hir.take().expect("typed HIR");
    let mut lanes = fixture.radix_lanes.clone();
    let mut types = fixture.types.clone();
    let mut interner = fixture.interner.clone();

    let report = super::specialize(
        &mut hir,
        &fixture.resolver,
        &mut lanes,
        &mut types,
        &mut interner,
    )
    .expect("specialize");
    assert_eq!(report.instance_defs.len(), 2);

    let names = function_names(&hir, &interner);
    assert!(
        names.contains(&"first_word__p1".to_owned()),
        "names: {names:?}"
    );
    assert!(
        names.contains(&"first_word__p4".to_owned()),
        "names: {names:?}"
    );
    assert!(
        !names.contains(&"first_word".to_owned()),
        "template should be removed: {names:?}"
    );
}

#[test]
fn page_generic_conversion_width_mismatch_refused_at_specialization() {
    let mut fixture = analyze_source_for_target_la(
        r#"
functio as_one_page_words<pagina P>(de P buf) → lista<w32, magnitudo 32> {
    redde buf ↦ lista<w32, magnitudo 32>
}

functio caller(de p2 a) → lista<w32, magnitudo 32> {
    redde as_one_page_words(a)
}
"#,
        Target::HirRust,
    );
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let mut hir = fixture.hir.take().expect("typed HIR");
    let mut lanes = fixture.radix_lanes.clone();
    let mut types = fixture.types.clone();
    let mut interner = fixture.interner.clone();

    let errors = super::specialize(
        &mut hir,
        &fixture.resolver,
        &mut lanes,
        &mut types,
        &mut interner,
    )
    .expect_err("p2 -> list<w32, size 32> must fail at specialization");
    assert!(
        errors.iter().any(|err| {
            err.args
                .iter()
                .any(|arg| arg.name == "issue" && arg.value == "bits_conversion_width_mismatch")
        }),
        "expected bits_conversion_width_mismatch, got: {errors:?}"
    );
}

#[test]
fn authored_function_matching_mangled_name_is_not_reused_as_numeric_instance() {
    let mut fixture = analyze_source_for_target_la(
        r#"
functio scale<fractus F>(F x, F factor) → F {
    redde x * factor
}

functio scale__f32(f32 x, f32 factor) → f32 {
    redde 999.0
}

incipit {
    sit f32 a ← 1.5
    sit f32 fa ← 2.0
    nota scale(a, fa)
    nota scale__f32(a, fa)
}
"#,
        Target::HirRust,
    );
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let mut hir = fixture.hir.take().expect("typed HIR");
    let mut lanes = fixture.radix_lanes.clone();
    let mut types = fixture.types.clone();
    let mut interner = fixture.interner.clone();

    let template_def = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(func) if interner.resolve(func.name) == "scale" => {
                Some(item.def_id)
            }
            _ => None,
        })
        .expect("scale template");
    let authored_def = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(func) if interner.resolve(func.name) == "scale__f32" => {
                Some(item.def_id)
            }
            _ => None,
        })
        .expect("authored scale__f32");

    // Keep the template across rounds so a second specialization request can verify
    // provenance-based reuse by `(template, witnesses)`.
    let report = super::specialize_with_options(
        &mut hir,
        &fixture.resolver,
        &mut lanes,
        &mut types,
        &mut interner,
        true,
        false,
        false,
    )
    .expect("numeric_specialize succeeds");

    assert_eq!(report.instance_defs.len(), 1);
    let (key, instance_def) = &report.instance_defs[0];
    assert_ne!(
        *instance_def, authored_def,
        "generated scale<f32> clone must not reuse unrelated authored scale__f32"
    );
    let names = function_names(&hir, &interner);
    assert!(names.contains(&"scale__f32".to_owned()), "names: {names:?}");
    assert!(
        names.contains(&"scale__f32__1".to_owned()),
        "generated clone must disambiguate around authored scale__f32: {names:?}"
    );
    let callees = collect_direct_callees(&hir, &interner);
    assert_eq!(
        callees,
        vec!["scale__f32__1".to_owned(), "scale__f32".to_owned()]
    );

    // Re-requesting the same `(template, f32)` witness must reuse `instance_def` via provenance
    // rather than creating a second clone or aliasing `authored_def`.
    let f32_witness = key.witnesses[0];
    let param_name = interner.intern("F");
    let second = crate::passes::air_specialize::specialize_requested_with_selector(
        &mut hir,
        &mut lanes,
        &mut types,
        &mut interner,
        &[crate::passes::air_specialize::AirSpecializationRequest {
            template: template_def,
            bindings: vec![radix_types::ResolvedGenericBinding {
                name: param_name,
                witness: f32_witness,
                source: radix_types::GenericBindingSource::Explicit,
            }],
        }],
        crate::passes::air_specialize::SpecializationSelector::NumericAll,
        false,
    );
    assert_eq!(second.instance_defs.len(), 1);
    assert_eq!(
        second.instance_defs[0].1, *instance_def,
        "second request for same template+witness must reuse recorded instance by provenance"
    );
}

#[test]
fn aliased_bounded_list_generic_conversion_widths() {
    for (kind, element, capacity, actual, mismatch) in [
        ("verbum", "b32", 1, "w2", true),
        ("verbum", "b32", 2, "w2", false),
        ("pagina", "b32", 1024, "p2", true),
        ("pagina", "b32", 2048, "p2", false),
    ] {
        let source = format!(
            r#"
typus MyBits = {element}
functio convert<{kind} T>(T x) → lista<MyBits, magnitudo {capacity}> {{
    redde x ↦ lista<MyBits, magnitudo {capacity}>
}}
functio caller({actual} x) → lista<MyBits, magnitudo {capacity}> {{
    redde convert(x)
}}
"#
        );
        let mut fixture = analyze_source_for_target_la(&source, Target::HirRust);
        assert!(fixture.success(), "{source}: {:?}", fixture.diagnostics);
        let result = super::specialize(
            &mut fixture.hir.take().expect("typed HIR"),
            &fixture.resolver,
            &mut fixture.radix_lanes.clone(),
            &mut fixture.types.clone(),
            &mut fixture.interner.clone(),
        );
        if mismatch {
            let errors = result.expect_err(&source);
            assert!(
                errors.iter().any(
                    |err| matches!(err.kind, SemanticErrorKind::ConversionInvalid)
                        && err.args.iter().any(|arg| arg.name == "issue"
                            && arg.value == "bits_conversion_width_mismatch")
                ),
                "{source}: {errors:?}"
            );
        } else {
            assert!(result.is_ok(), "{source}: {result:?}");
        }
    }
}

#[test]
fn aliased_bounded_b8_generic_conversion_widths() {
    for (kind, capacity, actual, mismatch) in [
        ("verbum", 7, "w2", true),
        ("verbum", 8, "w2", false),
        ("pagina", 8191, "p2", true),
        ("pagina", 8192, "p2", false),
    ] {
        let source = format!(
            r#"
typus MyBits = b8
functio convert<{kind} T>(T x) {{
    x ↦ lista<MyBits, magnitudo {capacity}> via le
}}
functio caller({actual} x) {{
    convert(x)
}}
"#
        );
        let mut fixture = analyze_source_for_target_la(&source, Target::HirRust);
        assert!(fixture.success(), "{source}: {:?}", fixture.diagnostics);
        let result = super::specialize(
            &mut fixture.hir.take().expect("typed HIR"),
            &fixture.resolver,
            &mut fixture.radix_lanes.clone(),
            &mut fixture.types.clone(),
            &mut fixture.interner.clone(),
        );
        if mismatch {
            let errors = result.expect_err(&source);
            assert!(
                errors.iter().any(
                    |err| matches!(err.kind, SemanticErrorKind::ConversionInvalid)
                        && err.args.iter().any(|arg| arg.name == "issue"
                            && arg.value == "bits_conversion_width_mismatch")
                ),
                "{source}: {errors:?}"
            );
        } else {
            assert!(result.is_ok(), "{source}: {result:?}");
        }
    }
}

#[test]
fn aliased_bounded_b32_via_remains_invalid() {
    let source = r#"
typus MyBits = b32
functio convert<verbum T>(T x) {
    x ↦ lista<MyBits, magnitudo 2> via le
}
"#;
    let fixture = analyze_source_for_target_la(source, Target::HirRust);
    assert!(
        fixture.diagnostics.iter().any(|err| matches!(
            err.kind,
            SemanticErrorKind::ConversionInvalid
        ) && err
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "conversio_via_target_takes_no_hint")),
        "{:?}",
        fixture.diagnostics
    );
}

#[test]
fn aliased_bounded_list_generic_source_conversion_widths() {
    for (kind, capacity, actual, mismatch) in [
        ("verbum", 1, "w2", true),
        ("verbum", 2, "w2", false),
        ("pagina", 1024, "p2", true),
        ("pagina", 2048, "p2", false),
    ] {
        let source = format!(
            r#"
typus MyBits = b32
typus OtherBits = MyBits
functio convert<{kind} T>(lista<OtherBits, magnitudo {capacity}> x) → T {{
    redde x ↦ T
}}
functio caller(lista<OtherBits, magnitudo {capacity}> x) → {actual} {{
    redde convert(x)
}}
"#
        );
        let mut fixture = analyze_source_for_target_la(&source, Target::HirRust);
        assert!(fixture.success(), "{source}: {:?}", fixture.diagnostics);
        let result = super::specialize(
            &mut fixture.hir.take().expect("typed HIR"),
            &fixture.resolver,
            &mut fixture.radix_lanes.clone(),
            &mut fixture.types.clone(),
            &mut fixture.interner.clone(),
        );
        if mismatch {
            let errors = result.expect_err(&source);
            assert!(
                errors.iter().any(
                    |err| matches!(err.kind, SemanticErrorKind::ConversionInvalid)
                        && err.args.iter().any(|arg| arg.name == "issue"
                            && arg.value == "bits_conversion_width_mismatch")
                ),
                "{source}: {errors:?}"
            );
        } else {
            assert!(result.is_ok(), "{source}: {result:?}");
        }
    }
}

#[test]
fn aliased_bounded_elements_checked_in_both_directions() {
    use radix_hir::{HirConversionTarget, HirId, HirLiteral};
    use radix_types::{BitsWidth, IndexExpr};

    for (page, element_width, matching_capacity) in [
        (false, 32, 2),
        (false, 8, 8),
        (true, 32, 2048),
        (true, 8, 8192),
        (true, 1024, 64),
    ] {
        for reverse in [false, true] {
            for mismatch in [false, true] {
                let mut types = TypeTable::new();
                let count = types.intern_index(IndexExpr::Literal(2));
                let concrete = if page {
                    Type::Pages { count }
                } else {
                    Type::Words { count }
                };
                let concrete = types.intern(concrete);
                let element = match element_width {
                    8 => types.intern(Type::Bits(BitsWidth::B8)),
                    32 => types.intern(Type::Bits(BitsWidth::B32)),
                    _ => {
                        let n = types.intern_index(IndexExpr::Literal(32));
                        types.intern(Type::Words { count: n })
                    }
                };
                let alias = types.intern(Type::Alias(radix_types::DefId(123), element));
                let alias = types.intern(Type::Alias(radix_types::DefId(124), alias));
                let capacity =
                    types.intern_index(IndexExpr::Literal(matching_capacity - u64::from(mismatch)));
                let list = types.intern(Type::BoundedArray {
                    element: alias,
                    capacity,
                });
                let (source_ty, target_ty) = if reverse {
                    (list, concrete)
                } else {
                    (concrete, list)
                };
                let source = HirExpression {
                    id: HirId(1),
                    kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
                    ty: Some(source_ty),
                    span: Span::default(),
                };
                let expr = HirExpression {
                    id: HirId(2),
                    kind: HirExpressionKind::Conversion {
                        source: Box::new(source),
                        target: HirConversionTarget::Type(target_ty),
                        params: vec![],
                        recovery: None,
                        route: None,
                        implicit: None,
                    },
                    ty: Some(target_ty),
                    span: Span::default(),
                };
                let mut checker = InstanceConstantStoreChecker {
                    types: &types,
                    errors: vec![],
                };
                if page {
                    checker.check_pages_conversion(&expr);
                } else {
                    checker.check_words_conversion(&expr);
                }
                if mismatch {
                    assert!(
                        checker.errors.iter().any(|err| matches!(
                            err.kind,
                            SemanticErrorKind::ConversionInvalid
                        ) && err
                            .args
                            .iter()
                            .any(|arg| arg.name == "issue"
                                && arg.value == "bits_conversion_width_mismatch")),
                        "page={page} element={element_width} reverse={reverse}: {:?}",
                        checker.errors
                    );
                } else {
                    assert!(
                        checker.errors.is_empty(),
                        "page={page} element={element_width} reverse={reverse}: {:?}",
                        checker.errors
                    );
                }
            }
        }
    }
}

#[test]
fn aliased_bounded_b8_generic_return_conversion() {
    for (kind, capacity, actual) in [("verbum", 8, "w2"), ("pagina", 8192, "p2")] {
        let source = format!(
            r#"
typus MyBits = b8
functio convert<{kind} T>(T x) → lista<MyBits, magnitudo {capacity}> {{
    redde x ↦ lista<MyBits, magnitudo {capacity}> via le
}}
functio caller({actual} x) → lista<MyBits, magnitudo {capacity}> {{
    redde convert(x)
}}
"#
        );
        let mut fixture = analyze_source_for_target_la(&source, Target::HirRust);
        assert!(fixture.success(), "{source}: {:?}", fixture.diagnostics);
        let result = super::specialize(
            &mut fixture.hir.take().expect("typed HIR"),
            &fixture.resolver,
            &mut fixture.radix_lanes.clone(),
            &mut fixture.types.clone(),
            &mut fixture.interner.clone(),
        );
        assert!(result.is_ok(), "{source}: {result:?}");
    }
}
