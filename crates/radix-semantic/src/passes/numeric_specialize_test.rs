#![cfg(feature = "private-tests")]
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
        &fixture.local_constant_facts,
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
        &fixture.local_constant_facts,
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
        &fixture.local_constant_facts,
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
        &fixture.local_constant_facts,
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
                domain_named: false,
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
                    has_default: false,
                },
                InterfaceParam {
                    ty: param_f.clone(),
                    mode: crate::SemanticParamMode::Owned,
                    optional: false,
                    sponte: false,
                    axis: false,
                    has_default: false,
                },
            ],
            ret: Box::new(param_f),
            err: None,
            is_async: false,
            is_generator: false,
            tensor_edge_policy_requirements: Vec::new(),
            eligibility: None,
            device: None,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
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
        BTreeMap::from([("scale".to_owned(), VisibilityTier::Public)]),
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
        &fixture.local_constant_facts,
    )
    .expect_err("cross-module call must be refused");

    assert_eq!(errors.len(), 1, "errors: {errors:?}");
    assert_eq!(errors[0].kind, SemanticErrorKind::OperandTypesInvalid);
    assert_eq!(
        errors[0].diagnostic_id,
        Some(radix_diagnostics::DiagnosticId::NumericParamCrossModuleUnspecialized)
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
        &fixture.local_constant_facts,
    )
    .expect_err("cross-module selective import call must be refused");

    assert_eq!(errors.len(), 1, "errors: {errors:?}");
    assert_eq!(errors[0].kind, SemanticErrorKind::OperandTypesInvalid);
    assert_eq!(
        errors[0].diagnostic_id,
        Some(radix_diagnostics::DiagnosticId::NumericParamCrossModuleUnspecialized)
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
        &fixture.local_constant_facts,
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
        vec![inf_ty.clone(), inf_ty.clone()]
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

functio caller(verba[8] a, verba[2] b) → vacuum {
    sit verba[8] r1 ← id(a)
    sit verba[2] r2 ← id(b)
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
        &fixture.local_constant_facts,
    )
    .expect("specialize");
    assert_eq!(report.instance_defs.len(), 2);

    let names = function_names(&hir, &interner);
    assert!(names.contains(&"id__b256".to_owned()), "names: {names:?}");
    assert!(names.contains(&"id__b64".to_owned()), "names: {names:?}");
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

functio caller(verba[4] a) → u32 {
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
        &fixture.local_constant_facts,
    )
    .expect_err("verba[4] -> u32 must fail at specialization");
    assert!(
        errors.iter().any(|err| {
            err.diagnostic_id == Some(radix_diagnostics::DiagnosticId::BitsConversionWidthMismatch)
        }),
        "expected bits_conversion_width_mismatch, got: {errors:?}"
    );
}

#[test]
fn page_generic_host_function_specializes_to_p1_and_p4() {
    let mut fixture = analyze_source_for_target_la(
        r#"
functio first_word<pagina P>(de P buf) → verba[32] {
    redde buf[0]
}

functio caller(de paginae[1] a, de paginae[4] b) → verba[32] {
    sit verba[32] r1 ← first_word(a)
    sit verba[32] r2 ← first_word(b)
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
        &fixture.local_constant_facts,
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
functio as_one_page_words<pagina P>(de P buf) → lista<verba[32], magnitudo 32> {
    redde buf ↦ lista<verba[32], magnitudo 32>
}

functio caller(de paginae[2] a) → lista<verba[32], magnitudo 32> {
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
        &fixture.local_constant_facts,
    )
    .expect_err("paginae[2] -> list<verba[32], size 32> must fail at specialization");
    assert!(
        errors.iter().any(|err| {
            err.diagnostic_id == Some(radix_diagnostics::DiagnosticId::BitsConversionWidthMismatch)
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
        &fixture.local_constant_facts,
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
        ("verbum", "b32", 1, "verba[2]", true),
        ("verbum", "b32", 2, "verba[2]", false),
        ("pagina", "b32", 1024, "paginae[2]", true),
        ("pagina", "b32", 2048, "paginae[2]", false),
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
            &fixture.local_constant_facts,
        );
        if mismatch {
            let errors = result.expect_err(&source);
            assert!(
                errors.iter().any(
                    |err| matches!(err.kind, SemanticErrorKind::ConversionInvalid)
                        && err.diagnostic_id
                            == Some(radix_diagnostics::DiagnosticId::BitsConversionWidthMismatch)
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
        ("verbum", 7, "verba[2]", true),
        ("verbum", 8, "verba[2]", false),
        ("pagina", 8191, "paginae[2]", true),
        ("pagina", 8192, "paginae[2]", false),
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
            &fixture.local_constant_facts,
        );
        if mismatch {
            let errors = result.expect_err(&source);
            assert!(
                errors.iter().any(
                    |err| matches!(err.kind, SemanticErrorKind::ConversionInvalid)
                        && err.diagnostic_id
                            == Some(radix_diagnostics::DiagnosticId::BitsConversionWidthMismatch)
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
        ) && err.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::ConversionViaTargetTakesNoHint)),
        "{:?}",
        fixture.diagnostics
    );
}

#[test]
fn aliased_bounded_list_generic_source_conversion_widths() {
    for (kind, capacity, actual, mismatch) in [
        ("verbum", 1, "verba[2]", true),
        ("verbum", 2, "verba[2]", false),
        ("pagina", 1024, "paginae[2]", true),
        ("pagina", 2048, "paginae[2]", false),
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
            &fixture.local_constant_facts,
        );
        if mismatch {
            let errors = result.expect_err(&source);
            assert!(
                errors.iter().any(
                    |err| matches!(err.kind, SemanticErrorKind::ConversionInvalid)
                        && err.diagnostic_id
                            == Some(radix_diagnostics::DiagnosticId::BitsConversionWidthMismatch)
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
                    Type::Bits(BitsWidth::B64)
                };
                let concrete = types.intern(concrete);
                let element = match element_width {
                    8 => types.intern(Type::Bits(BitsWidth::B8)),
                    32 => types.intern(Type::Bits(BitsWidth::B32)),
                    _ => types.intern(Type::Bits(BitsWidth::Width(1024))),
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
                let interner = Interner::new();
                let mut checker = InstanceConstantStoreChecker {
                    family: None,
                    types: &types,
                    interner: &interner,
                    errors: vec![],
                    failure_sink: None,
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
                        ) && err.diagnostic_id
                            == Some(radix_diagnostics::DiagnosticId::BitsConversionWidthMismatch)),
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
    for (kind, capacity, actual) in [("verbum", 8, "verba[2]"), ("pagina", 8192, "paginae[2]")] {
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
            &fixture.local_constant_facts,
        );
        assert!(result.is_ok(), "{source}: {result:?}");
    }
}

#[test]
fn conversion_via_policy_param_accepts_forwarded_valid_bindings_and_rejects_mismatches() {
    let cases = [
        // Forwarded two functions: infallible endian read + fallible radix parse with ⊥.
        (
            "forwarded_endian_and_radix_accept",
            r#"
functio leaf_endian<via E>(lista<b8, magnitudo 4> raw) → u32 {
    redde raw ↦ u32 via E
}
functio mid_endian<via E>(lista<b8, magnitudo 4> raw) → u32 {
    redde leaf_endian<via E>(raw)
}
functio leaf_radix<via R>(textus s) → u32 {
    varia u32 out ← 0
    out ↤ s via R ⊥ 0
    redde out
}
functio mid_radix<via R>(textus s) → u32 {
    redde leaf_radix<via R>(s)
}
incipit {
    sit u32 seed ← 258
    sit lista<b8, magnitudo 4> raw ← seed ↦ lista<b8, magnitudo 4> via be
    nota mid_endian<via be>(raw)
    nota mid_radix<via hex>("ff")
}
"#,
            None,
        ),
        // Endian read bound to radix hint -> SEM016 conversio_via_policy_param_mismatch.
        (
            "endian_bound_to_hex_rejects",
            r#"
functio read_u32<via E>(lista<b8, magnitudo 4> raw) → u32 {
    redde raw ↦ u32 via E
}
incipit {
    sit u32 seed ← 258
    sit lista<b8, magnitudo 4> raw ← seed ↦ lista<b8, magnitudo 4> via be
    nota read_u32<via hex>(raw)
}
"#,
            Some("hex"),
        ),
        // Non-conversion policy word (e.g. `summa`) -> SEM016 conversio_via_policy_param_mismatch.
        (
            "non_conversion_policy_word_rejects",
            r#"
functio parse_u32<via R>(textus s) → u32 {
    redde s ↦ u32 via R ⊥ 0
}
incipit {
    nota parse_u32<via summa>("ff")
}
"#,
            Some("summa"),
        ),
        // Concrete ASCII literal capacity check: 255 fits ascii<2> in hex (2 digits) but not ascii<1> or oct (3 digits).
        (
            "ascii_pack_literal_capacity_hex_fits_2",
            r#"
functio pack2<via R>() → ascii<magnitudo 2> {
    redde 255 ↦ ascii<magnitudo 2> via R
}
incipit {
    nota pack2<via hex>()
}
"#,
            None,
        ),
        (
            "ascii_pack_literal_capacity_oct_overflows_2",
            r#"
functio pack2<via R>() → ascii<magnitudo 2> {
    redde 255 ↦ ascii<magnitudo 2> via R
}
incipit {
    nota pack2<via oct>()
}
"#,
            Some("oct"),
        ),
        (
            "ascii_pack_literal_capacity_hex_overflows_1",
            r#"
functio pack1<via R>() → ascii<magnitudo 1> {
    redde 255 ↦ ascii<magnitudo 1> via R
}
incipit {
    nota pack1<via hex>()
}
"#,
            Some("hex"),
        ),
        // Fallibility context parity: unhandled fallible rounding rejects, explicit `⇥ textus` accepts.
        (
            "unhandled_fallible_rounding_rejects",
            r#"
functio quantize<via R>(f32 x) → i32 {
    redde x ↦ i32 via R
}
incipit {
    nota quantize<via floor>(1.5 ↦ f32)
}
"#,
            Some("floor"),
        ),
        (
            "explicit_channel_fallible_rounding_accepts",
            r#"
functio quantize<via R>(f32 x) → i32 ⇥ textus {
    redde x ↦ i32 via R
}
incipit {
    nota quantize<via floor>(1.5 ↦ f32)
}
"#,
            None,
        ),
        // Assignment form (`↤`) rejects incompatible hint binding too.
        (
            "assign_form_mismatch_rejects",
            r#"
functio assign_parse<via R>(textus s) → u32 {
    varia u32 out ← 0
    out ↤ s via R ⊥ 0
    redde out
}
incipit {
    nota assign_parse<via be>("ff")
}
"#,
            Some("be"),
        ),
        // `code` hint: `ascii[1] ↦ u32` is infallible; `u32 ↦ ascii[1]` is fallible and needs handler/recovery.
        (
            "code_infallible_char_to_u32_accepts",
            r#"
functio to_cp<via C>(ascii[1] ch) → u32 {
    redde ch ↦ u32 via C
}
incipit {
    nota to_cp<via code>('A')
}
"#,
            None,
        ),
        (
            "code_unhandled_u32_to_char_rejects",
            r#"
functio from_cp<via C>(u32 n) → ascii[1] {
    redde n ↦ ascii[1] via C
}
incipit {
    nota from_cp<via code>(65 ↦ u32)
}
"#,
            Some("code"),
        ),
    ];

    for (label, source, expected_rejected_hint) in cases {
        let mut fixture = analyze_source_for_target_la(source, Target::MirClif);
        assert!(
            fixture.success(),
            "{label}: template analysis failed: {:?}",
            fixture.diagnostics
        );
        let result = super::specialize(
            &mut fixture.hir.take().expect("typed HIR"),
            &fixture.resolver,
            &mut fixture.radix_lanes.clone(),
            &mut fixture.types.clone(),
            &mut fixture.interner.clone(),
            &fixture.local_constant_facts,
        );
        if let Some(hint) = expected_rejected_hint {
            let errors = result.expect_err(label);
            assert!(
                errors.iter().any(|err| {
                    matches!(err.kind, SemanticErrorKind::ConversionInvalid)
                        && err.diagnostic_id
                            == Some(
                                radix_diagnostics::DiagnosticId::ConversionViaPolicyParamMismatch,
                            )
                        && err
                            .args
                            .iter()
                            .any(|arg| arg.name == "hint" && arg.value == hint)
                }),
                "{label}: expected SEM016 conversio_via_policy_param_mismatch(hint={hint}), got {errors:?}"
            );
        } else {
            assert!(result.is_ok(), "{label}: unexpected error: {result:?}");
        }
    }
}

#[test]
fn conversion_via_policy_param_refuses_inferred_sink_and_trap_hole() {
    let rejected_cases = [
        (
            "bare_inferred_call_default",
            r#"
functio identity(i64 n) → i64 ⇥ textus { redde n }
functio cast<via R>(f64 x) → i64 {
    redde identity(x ↦ i64 via R) ⊥ 0
}
"#,
        ),
        (
            "capta_trap_hole",
            r#"
functio parse_in_trap<via R>(textus s) {
    sit _ r ← capta {
        redde s ↦ u32 via R
    }
    nota r
}
"#,
        ),
    ];
    for (label, source) in rejected_cases {
        let fixture = analyze_source_for_target_la(source, Target::MirClif);
        assert!(
            fixture.diagnostics.iter().any(|err| {
                matches!(err.kind, SemanticErrorKind::ConversionInvalid)
                    && err.diagnostic_id
                        == Some(
                            radix_diagnostics::DiagnosticId::ConversionViaPolicyParamInferredSink,
                        )
            }),
            "{label}: expected SEM016 conversio_via_policy_param_inferred_sink, got {:?}",
            fixture.diagnostics
        );
    }

    // Both inferred catch bindings and inline recovery are accepted.
    let accepted = r#"
functio parse_in_catch<via R>(textus s) → u32 {
    fac {
        redde s ↦ u32 via R
    } cape err {
        redde 0 ↦ u32
    }
}
functio parse_with_inline_recovery<via R>(textus s) → u32 {
    fac {
        redde s ↦ u32 via R ⊥ (0 ↦ u32)
    } cape err {
        redde 0 ↦ u32
    }
}
"#;
    let fixture = analyze_source_for_target_la(accepted, Target::MirClif);
    assert!(
        fixture.success(),
        "caught conversions should be accepted: {:?}",
        fixture.diagnostics
    );
    struct Catches(Vec<radix_types::TypeId>);
    impl HirVisitor for Catches {
        fn visit_cape(&mut self, catch: &radix_hir::HirCatch) {
            self.0.push(catch.binding_ty.expect("catch binding"));
            radix_hir::visit::walk_cape(self, catch);
        }
    }
    let mut catches = Catches(Vec::new());
    radix_hir::visit::walk_program(&mut catches, fixture.hir.as_ref().unwrap());
    assert_eq!(catches.0.len(), 2);
    assert_eq!(
        fixture.types.get(catches.0[0]),
        &radix_types::Type::Primitive(radix_types::Primitive::String)
    );
}

#[test]
fn conversion_via_bits_stays_retired_even_when_declared_as_policy_param() {
    let source = r#"
functio bad<via Bits>(f32 x) → u32 {
    redde x ↦ u32 via Bits
}
"#;
    let fixture = analyze_source_for_target_la(source, Target::MirClif);
    assert!(
        fixture.diagnostics.iter().any(|err| {
            matches!(err.kind, SemanticErrorKind::ConversionInvalid)
                && err.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::ConversionViaBitsRetired)
        }),
        "expected conversio_via_bits_retired, got {:?}",
        fixture.diagnostics
    );
}

#[test]
fn conversion_policy_param_corpus_sources_specialize_in_both_locales() {
    let cases = [
        (
            "en",
            include_str!("../../../../corpus/behavior/conversion-policy-param/en/main.fab"),
            false,
        ),
        (
            "la",
            include_str!("../../../../corpus/behavior/conversion-policy-param/la/main.fab"),
            false,
        ),
        (
            "en",
            include_str!("../../../../corpus/reference/reject/conversion-policy-param/en/main.fab"),
            true,
        ),
        (
            "la",
            include_str!("../../../../corpus/reference/reject/conversion-policy-param/la/main.fab"),
            true,
        ),
    ];
    for (locale, case, rejects) in cases {
        let source = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split("\n+++ text stdout")
            .next()
            .unwrap();
        let pack = crate::locale::LocalePack::from_toml_path(
            crate::locale::workspace_locale_pack_path(locale),
        )
        .unwrap();
        let mut config = PassConfig::for_target(Target::MirClif);
        config.locale_pack = Some(pack.clone());
        let mut fixture = crate::test_support::analyze_source_with_config(source, config);
        assert!(fixture.success(), "{locale}: {:?}", fixture.diagnostics);
        let result = super::specialize_with_options_and_locale(
            &mut fixture.hir.take().expect("typed HIR"),
            &fixture.resolver,
            &mut fixture.radix_lanes.clone(),
            &mut fixture.types.clone(),
            &mut fixture.interner.clone(),
            true,
            false,
            true,
            Some(&pack),
            &fixture.local_constant_facts,
        );
        if rejects {
            let errors = result.expect_err(locale);
            assert!(
                errors.iter().any(|error| error.diagnostic_id
                    == Some(DiagnosticId::ConversionViaPolicyParamMismatch)
                    && error.args.iter().any(|arg| arg.name == "hint"
                        && arg.value == if locale == "en" { "sum" } else { "summa" })),
                "{locale}: {errors:?}"
            );
        } else {
            assert!(result.is_ok(), "{locale}: {result:?}");
        }
    }
}

#[test]
fn operator_via_policy_param_accepts_valid_and_rejects_incompatible_bindings() {
    let cases: &[(&str, &str, Option<radix_diagnostics::DiagnosticId>)] = &[
        // Valid grouped sum + grouped max with coalesce each + forwarded sort + valid scan + range sum.
        (
            "valid_forwarded_reduce_sort_scan_range",
            r#"
genus Item {
    sit signatus score
}
functio reduce_rows<magnitudo R, magnitudo C, via Op>(tensor<f32, [R, C]> x) → tensor<f32, [R]> {
    redde reducta via Op ex x apud [r, c] pro r sit v { redde v }
}
functio forward_rows<magnitudo R, magnitudo C, via Op>(tensor<f32, [R, C]> x) → tensor<f32, [R]> {
    redde reduce_rows<via Op>(x)
}
functio reduce_rows_fill<magnitudo R, magnitudo C, via Op>(tensor<f32, [R, C]> x) → tensor<f32, [R]> {
    redde reducta via Op ex x apud [r, c] pro r sit v { redde v } vel singula 0.0
}
functio reduce_opt<via Op>(tensor<f32, [4]> xs) → f32 ∪ nihil {
    redde reducta via Op ex xs
}
functio reduce_range<via Op>(signatus n) → signatus {
    redde reducta via Op ex 0 ‥ n sit k { redde k }
}
functio sort_by_score<via Dir>(lista<Item> items) → lista<Item> {
    redde ordinata via Dir ex items sit x { redde x.score }
}
functio forward_sort<via Dir>(lista<Item> items) → lista<Item> {
    redde sort_by_score<via Dir>(items)
}
@ publica
@ nucleum
functio scan_vals<via Op>(tensor<f32, [4]> xs) → tensor<f32, [4]> {
    redde scan via Op ex xs apud [i] filum lane sit v { redde v }
}
@ publica
@ nucleum
functio scan_pred_count<via Op>(tensor<f32, [4]> xs) → tensor<i32, [4]> {
    redde scan via Op ex xs apud [i] filum lane sit v { redde v ≻ 0.0 }
}
incipit {
    sit tensor<f32, [2, 3]> m ↤ [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    sit tensor<f32, [4]> xs ↤ [1.0, 2.0, 3.0, 4.0]
    sit lista<Item> items ← [Item { score ← 2 }, Item { score ← 1 }]
    nota forward_rows<via summa>(m)
    nota reduce_rows_fill<via maxima>(m)
    nota reduce_opt<via summa>(xs)
    nota reduce_range<via summa>(5)
    nota forward_sort<via ascendens>(items)
    nota forward_sort<via descendens>(items)
    nota scan_vals<via summa>(xs)
    nota scan_vals<via maxima>(xs)
    nota scan_pred_count<via numeratio>(xs)
}
"#,
            None,
        ),
        // Grouped max without `vel singula` on non-optional cells -> E1006.
        (
            "grouped_max_without_coalesce_each",
            r#"
functio reduce_rows<magnitudo R, magnitudo C, via Op>(tensor<f32, [R, C]> x) → tensor<f32, [R]> {
    redde reducta via Op ex x apud [r, c] pro r sit v { redde v }
}
incipit {
    sit tensor<f32, [2, 3]> m ↤ [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    nota reduce_rows<via maxima>(m)
}
"#,
            Some(radix_diagnostics::DiagnosticId::ReductionGroupCellsMayBeEmpty),
        ),
        // Grouped sum with `vel singula` -> E1013 identity not applicable.
        (
            "grouped_sum_with_identity",
            r#"
functio reduce_rows_fill<magnitudo R, magnitudo C, via Op>(tensor<f32, [R, C]> x) → tensor<f32, [R]> {
    redde reducta via Op ex x apud [r, c] pro r sit v { redde v } vel singula 0.0
}
incipit {
    sit tensor<f32, [2, 3]> m ↤ [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    nota reduce_rows_fill<via summa>(m)
}
"#,
            Some(radix_diagnostics::DiagnosticId::ReductionIdentityNotApplicable),
        ),
        // Grouped first -> E1010 group op unsupported.
        (
            "grouped_first_unsupported",
            r#"
functio reduce_rows<magnitudo R, magnitudo C, via Op>(tensor<f32, [R, C]> x) → tensor<f32, [R]> {
    redde reducta via Op ex x apud [r, c] pro r sit v { redde v }
}
incipit {
    sit tensor<f32, [2, 3]> m ↤ [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    nota reduce_rows<via prima>(m)
}
"#,
            Some(radix_diagnostics::DiagnosticId::ReductionGroupOpUnsupported),
        ),
        // Reduction bound to sort direction word -> E1033 unknown reduction operator.
        (
            "reduce_bound_to_direction_word",
            r#"
functio fold<via Op>(tensor<f32, [4]> xs) → f32 {
    redde reducta via Op ex xs
}
incipit {
    sit tensor<f32, [4]> xs ↤ [1.0, 2.0, 3.0, 4.0]
    nota fold<via ascendens>(xs)
}
"#,
            Some(radix_diagnostics::DiagnosticId::ReductionUnknownOperator),
        ),
        // Reduction count on bool predicate term expecting bool result -> E0820 TypeMismatch.
        (
            "reduce_count_result_type_mismatch",
            r#"
functio fold_bool<via Op>(tensor<f32, [4]> xs) → bivalens {
    redde reducta via Op ex xs sit v { redde v ≻ 0.0 }
}
incipit {
    sit tensor<f32, [4]> xs ↤ [1.0, -1.0, 2.0, 3.0]
    nota fold_bool<via numeratio>(xs)
}
"#,
            Some(radix_diagnostics::DiagnosticId::TypeMismatch),
        ),
        // Filtered ungrouped max expecting non-optional -> E1016 nullable result requires coalesce.
        (
            "filtered_max_requires_coalesce",
            r#"
functio fold_pos<via Op>(tensor<f32, [4]> xs) → f32 {
    redde reducta via Op ex xs sit v si v ≻ 0.0 { redde v }
}
incipit {
    sit tensor<f32, [4]> xs ↤ [1.0, 2.0, 3.0, 4.0]
    nota fold_pos<via maxima>(xs)
}
"#,
            Some(radix_diagnostics::DiagnosticId::ReductionNullableResultRequiresCoalesce),
        ),
        // Range reduction bound to positional argmax -> E1025.
        (
            "range_reduce_positional_rejected",
            r#"
functio fold_range<via Op>(signatus n) → signatus {
    redde reducta via Op ex 0 ‥ n sit k { redde k }
}
incipit {
    nota fold_range<via argmaxima>(5)
}
"#,
            Some(radix_diagnostics::DiagnosticId::ReductionRangeSourcePositional),
        ),
        // Bodyless range reduction bound to `omnia` -> E1026 range source requires body.
        (
            "range_reduce_bodyless_all_rejected",
            r#"
functio fold_range<via Op>(signatus n) → bivalens {
    redde reducta via Op ex 0 ‥ n
}
incipit {
    nota fold_range<via omnia>(5)
}
"#,
            Some(radix_diagnostics::DiagnosticId::ReductionRangeSourceRequiresBody),
        ),
        // Scan bound to positional `prima` -> E1047 scan operator unsupported.
        (
            "scan_positional_first_rejected",
            r#"
@ publica
@ nucleum
functio scan_vals<via Op>(tensor<f32, [4]> xs) → tensor<f32, [4]> {
    redde scan via Op ex xs apud [i] filum lane sit v { redde v }
}
incipit {
    sit tensor<f32, [4]> xs ↤ [1.0, 2.0, 3.0, 4.0]
    nota scan_vals<via prima>(xs)
}
"#,
            Some(radix_diagnostics::DiagnosticId::ScanOperatorUnsupported),
        ),
        // Exclusive scan bound to `maxima` -> E1043 exclusive extremum unsupported.
        (
            "scan_exclusive_max_rejected",
            r#"
@ publica
@ nucleum
functio scan_excl<via Op>(tensor<f32, [4]> xs) → tensor<f32, [4]> {
    redde scan via Op total exclusive ex xs apud [i] filum lane sit v { redde v }
}
incipit {
    sit tensor<f32, [4]> xs ↤ [1.0, 2.0, 3.0, 4.0]
    nota scan_excl<via maxima>(xs)
}
"#,
            Some(radix_diagnostics::DiagnosticId::ScanExclusiveExtremumUnsupported),
        ),
        // Scan bound to `numeratio` on bool term expecting bool tensor -> E0820 TypeMismatch.
        (
            "scan_count_result_type_mismatch",
            r#"
@ publica
@ nucleum
functio scan_pred<via Op>(tensor<f32, [4]> xs) → tensor<bivalens, [4]> {
    redde scan via Op ex xs apud [i] filum lane sit v { redde v ≻ 0.0 }
}
incipit {
    sit tensor<f32, [4]> xs ↤ [1.0, 2.0, 3.0, 4.0]
    nota scan_pred<via numeratio>(xs)
}
"#,
            Some(radix_diagnostics::DiagnosticId::TypeMismatch),
        ),
        // Scan bound to non-operator word -> E1052 unknown scan operator.
        (
            "scan_unknown_word_rejected",
            r#"
@ publica
@ nucleum
functio scan_vals<via Op>(tensor<f32, [4]> xs) → tensor<f32, [4]> {
    redde scan via Op ex xs apud [i] filum lane sit v { redde v }
}
incipit {
    sit tensor<f32, [4]> xs ↤ [1.0, 2.0, 3.0, 4.0]
    nota scan_vals<via ascendens>(xs)
}
"#,
            Some(radix_diagnostics::DiagnosticId::ScanUnknownOperator),
        ),
        // Sort bound to reduction operator -> E1066 unknown sort direction.
        (
            "sort_bound_to_reduction_word",
            r#"
functio sort_nums<via Dir>(lista<signatus> xs) → lista<signatus> {
    redde ordinata via Dir ex xs
}
incipit {
    sit lista<signatus> xs ← [3, 1, 2]
    nota sort_nums<via summa>(xs)
}
"#,
            Some(radix_diagnostics::DiagnosticId::SortUnknownDirection),
        ),
    ];

    for (label, source, expected_id) in cases {
        let mut fixture = analyze_source_for_target_la(source, Target::MirClif);
        assert!(
            fixture.success(),
            "{label}: template analysis failed: {:?}",
            fixture.diagnostics
        );
        let result = super::specialize(
            &mut fixture.hir.take().expect("typed HIR"),
            &fixture.resolver,
            &mut fixture.radix_lanes.clone(),
            &mut fixture.types.clone(),
            &mut fixture.interner.clone(),
            &fixture.local_constant_facts,
        );
        if let Some(id) = expected_id {
            let errors = result.expect_err(label);
            assert!(
                errors.iter().any(|err| err.diagnostic_id == Some(*id)),
                "{label}: expected diagnostic {id:?}, got {errors:?}"
            );
        } else {
            assert!(result.is_ok(), "{label}: unexpected error: {result:?}");
        }
    }
}

#[test]
fn operator_policy_corpus_specializes_in_en() {
    let case = include_str!(
        "../../../../corpus/behavior/generic-params/policy-generic-head-via-en/main.fab"
    );
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split("\n+++ text stdout")
        .next()
        .unwrap();
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap();
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack.clone());
    let mut fixture = crate::test_support::analyze_source_with_config(source, config);
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let result = super::specialize_with_options_and_locale(
        &mut fixture.hir.take().unwrap(),
        &fixture.resolver,
        &mut fixture.radix_lanes.clone(),
        &mut fixture.types.clone(),
        &mut fixture.interner.clone(),
        true,
        false,
        true,
        Some(&pack),
        &fixture.local_constant_facts,
    );
    assert!(result.is_ok(), "{result:?}");
}

#[test]
fn operator_via_policy_param_en_locale_resolves_authored_words_and_rejects_mismatches() {
    let en_pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load en pack");

    let cases: &[(&str, &str, Option<radix_diagnostics::DiagnosticId>)] = &[
        (
            "en_valid_reduce_scan_sort",
            r#"
class Item {
    let signed score
}
fn reduce_rows<size R, size C, via Op>(tensor<f32, [R, C]> x) → tensor<f32, [R]> {
    return reduce via Op from x at [r, c] per r let v { return v }
}
fn reduce_rows_fill<size R, size C, via Op>(tensor<f32, [R, C]> x) → tensor<f32, [R]> {
    return reduce via Op from x at [r, c] per r let v { return v } coalesce each 0.0
}
fn fold_pred<via Op>(tensor<f32, [4]> xs) → bool {
    return reduce via Op from xs let v { return v ≻ 0.0 }
}
fn fold_count<via Op>(tensor<f32, [4]> xs) → signed {
    return reduce via Op from xs let v { return v ≻ 0.0 }
}
fn sort_items<via Dir>(list<Item> items) → list<Item> {
    return sort via Dir from items let x { return x.score }
}
@ public
kernel scan_vals<via Op>(tensor<f32, [4]> xs) → tensor<f32, [4]> {
    return scan via Op from xs at [i] order asc thread lane let v { return v }
}
main {
    let tensor<f32, [2, 3]> m ↤ [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    let tensor<f32, [4]> xs ↤ [1.0, 2.0, 3.0, 4.0]
    let list<Item> items ← [Item { score ← 2 }, Item { score ← 1 }]
    print reduce_rows<via sum>(m)
    print reduce_rows_fill<via max>(m)
    print reduce_rows_fill<via min>(m)
    print fold_pred<via all>(xs)
    print fold_pred<via any>(xs)
    print fold_count<via count>(xs)
    print sort_items<via asc>(items)
    print sort_items<via desc>(items)
    print scan_vals<via sum>(xs)
    print scan_vals<via product>(xs)
}
"#,
            None,
        ),
        (
            "en_forwarded_reduce",
            r#"
fn fold<via Op>(tensor<f32, [4]> xs) → f32 {
    return reduce via Op from xs
}
fn forward<via P>(tensor<f32, [4]> xs) → f32 {
    return fold<via P>(xs)
}
main {
    let tensor<f32, [4]> xs ↤ [1.0, 2.0, 3.0, 4.0]
    print fold<via sum>(xs)
    print forward<via sum>(xs)
}
"#,
            None,
        ),
        (
            "en_forwarded_reduce_unknown",
            r#"
fn fold<via Op>(tensor<f32, [4]> xs) → f32 {
    return reduce via Op from xs
}
fn forward<via P>(tensor<f32, [4]> xs) → f32 {
    return fold<via P>(xs)
}
main {
    let tensor<f32, [4]> xs ↤ [1.0, 2.0, 3.0, 4.0]
    print forward<via asc>(xs)
}
"#,
            Some(radix_diagnostics::DiagnosticId::ReductionUnknownOperator),
        ),
        (
            "en_reduce_wrong_slot_asc",
            r#"
fn fold<via Op>(tensor<f32, [4]> xs) → f32 {
    return reduce via Op from xs
}
main {
    let tensor<f32, [4]> xs ↤ [1.0, 2.0, 3.0, 4.0]
    print fold<via asc>(xs)
}
"#,
            Some(radix_diagnostics::DiagnosticId::ReductionUnknownOperator),
        ),
        (
            "en_reduce_term_not_bool",
            r#"
fn fold<via Op>(tensor<f32, [4]> xs) → bool {
    return reduce via Op from xs let v { return v }
}
main {
    let tensor<f32, [4]> xs ↤ [1.0, 2.0, 3.0, 4.0]
    print fold<via all>(xs)
}
"#,
            Some(radix_diagnostics::DiagnosticId::ReductionTermTypeNotBool),
        ),
        (
            "en_reduce_term_not_scalar",
            r#"
fn fold<via Op>(tensor<f32, [4]> xs) → bool {
    return reduce via Op from xs let v { return v ≻ 0.0 }
}
main {
    let tensor<f32, [4]> xs ↤ [1.0, 2.0, 3.0, 4.0]
    print fold<via sum>(xs)
}
"#,
            Some(radix_diagnostics::DiagnosticId::ReductionTermTypeNotScalar),
        ),
        (
            "en_scan_wrong_slot_asc",
            r#"
@ public
kernel scan_vals<via Op>(tensor<f32, [4]> xs) → tensor<f32, [4]> {
    return scan via Op from xs at [i] order asc thread lane let v { return v }
}
main {
    let tensor<f32, [4]> xs ↤ [1.0, 2.0, 3.0, 4.0]
    print scan_vals<via asc>(xs)
}
"#,
            Some(radix_diagnostics::DiagnosticId::ScanUnknownOperator),
        ),
        (
            "en_scan_unsupported_first",
            r#"
@ public
kernel scan_vals<via Op>(tensor<f32, [4]> xs) → tensor<f32, [4]> {
    return scan via Op from xs at [i] order asc thread lane let v { return v }
}
main {
    let tensor<f32, [4]> xs ↤ [1.0, 2.0, 3.0, 4.0]
    print scan_vals<via first>(xs)
}
"#,
            Some(radix_diagnostics::DiagnosticId::ScanOperatorUnsupported),
        ),
        (
            "en_sort_wrong_slot_sum",
            r#"
fn sort_nums<via Dir>(list<signed> xs) → list<signed> {
    return sort via Dir from xs
}
main {
    let list<signed> xs ← [3, 1, 2]
    print sort_nums<via sum>(xs)
}
"#,
            Some(radix_diagnostics::DiagnosticId::SortUnknownDirection),
        ),
    ];

    for (label, source, expected_id) in cases {
        let mut config = PassConfig::for_target(Target::MirClif);
        config.locale_pack = Some(en_pack.clone());
        let mut fixture = crate::test_support::analyze_source_with_config(source, config);
        assert!(
            fixture.success(),
            "{label}: template analysis failed: {:?}",
            fixture.diagnostics
        );
        let result = super::specialize_with_options_and_locale(
            &mut fixture.hir.take().expect("typed HIR"),
            &fixture.resolver,
            &mut fixture.radix_lanes.clone(),
            &mut fixture.types.clone(),
            &mut fixture.interner.clone(),
            true,
            false,
            true,
            Some(&en_pack),
            &fixture.local_constant_facts,
        );
        if let Some(id) = expected_id {
            let errors = result.expect_err(label);
            assert!(
                errors.iter().any(|err| err.diagnostic_id == Some(*id)),
                "{label}: expected diagnostic {id:?}, got {errors:?}"
            );
        } else {
            assert!(result.is_ok(), "{label}: unexpected error: {result:?}");
        }
    }
}

#[test]
fn generic_same_width_non_byte_list_bits_bitcasts_are_refused() {
    let en_pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("en pack");

    let cases = [
        (
            "u4_to_bits4_list",
            r#"
fn cast_list<bits B, unsigned U>(list<U> xs) → list<B> {
    return xs ↦ list<B>
}
main {
    let list<unsigned[4]> xs ← [1, 2]
    let list<bits[4]> ys ← cast_list<bits[4], unsigned[4]>(xs)
    print ys
}
"#,
        ),
        (
            "bits4_to_bits4_list",
            r#"
fn id_bits_list<bits B>(list<B> xs) → list<B> {
    return xs ↦ list<B>
}
main {
    let list<bits[4]> xs ← []
    let list<bits[4]> ys ← id_bits_list<bits[4]>(xs)
    print ys
}
"#,
        ),
        (
            "bits4_to_bits4_list_with_via",
            r#"
fn id_bits_list_be<bits B>(list<B> xs) → list<B> {
    return xs ↦ list<B> via be
}
main {
    let list<bits[4]> xs ← []
    let list<bits[4]> ys ← id_bits_list_be<bits[4]>(xs)
    print ys
}
"#,
        ),
    ];

    for (label, source) in cases {
        let mut config = PassConfig::for_target(Target::MirClif);
        config.locale_pack = Some(en_pack.clone());
        let mut fixture = crate::test_support::analyze_source_with_config(source, config);
        assert!(
            fixture.success(),
            "{label}: template analysis failed: {:?}",
            fixture.diagnostics
        );
        let errors = super::specialize_with_options_and_locale(
            &mut fixture.hir.take().expect("typed HIR"),
            &fixture.resolver,
            &mut fixture.radix_lanes.clone(),
            &mut fixture.types.clone(),
            &mut fixture.interner.clone(),
            true,
            false,
            true,
            Some(&en_pack),
            &fixture.local_constant_facts,
        )
        .expect_err(label);
        assert!(
            errors.iter().any(|err| {
                matches!(err.kind, SemanticErrorKind::ConversionInvalid)
                    && err.diagnostic_id
                        == Some(radix_diagnostics::DiagnosticId::BitsConversionWidthMismatch)
            }),
            "{label}: expected BitsConversionWidthMismatch, got {errors:?}"
        );
    }
}

#[test]
fn decimal_param_literals_validated_at_specialization() {
    use radix_diagnostics::DiagnosticId;
    use radix_target::Target;

    let en_pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("en pack");

    let bad_cases = [
        (
            "over_precision_decimal_literal",
            r#"
fn over_precision<decimal D>() → D {
    return 0.123
}
main {
    let decimal[8, 2] a ← over_precision<decimal[8, 2]>()
    print a
}
"#,
        ),
        (
            "out_of_range_decimal_literal",
            r#"
fn out_of_range<decimal D>() → D {
    return 999.0
}
main {
    let decimal[8, 2] a ← out_of_range<decimal[8, 2]>()
    print a
}
"#,
        ),
        (
            "out_of_range_integer_literal_as_decimal",
            r#"
fn out_of_range_int<decimal D>() → D {
    return 999
}
main {
    let decimal[8, 2] a ← out_of_range_int<decimal[8, 2]>()
    print a
}
"#,
        ),
        (
            "negated_out_of_range_decimal_literal",
            r#"
fn neg_too_small<decimal D>() → D {
    return -1.29
}
main {
    let decimal[8, 2] a ← neg_too_small<decimal[8, 2]>()
    print a
}
"#,
        ),
    ];

    for (label, source) in bad_cases {
        let mut config = PassConfig::for_target(Target::MirClif);
        config.locale_pack = Some(en_pack.clone());
        let mut fixture = crate::test_support::analyze_source_with_config(source, config);
        assert!(
            fixture.success(),
            "{label}: template analysis failed: {:?}",
            fixture.diagnostics
        );
        let errors = super::specialize_with_options_and_locale(
            &mut fixture.hir.take().expect("typed HIR"),
            &fixture.resolver,
            &mut fixture.radix_lanes.clone(),
            &mut fixture.types.clone(),
            &mut fixture.interner.clone(),
            true,
            false,
            true,
            Some(&en_pack),
            &fixture.local_constant_facts,
        )
        .expect_err(label);
        assert!(
            errors.iter().any(|err| {
                matches!(err.kind, SemanticErrorKind::TypeMismatch)
                    && err.diagnostic_id == Some(DiagnosticId::DecimalLiteralOutOfRange)
            }),
            "{label}: expected DecimalLiteralOutOfRange, got {errors:?}"
        );
    }

    // Boundary literals that fit `decimal[8, 2]` (including `-1.28`, `1.27`, `-1`, `1`)
    // must specialize cleanly without false errors.
    let ok_source = r#"
fn boundary<decimal D>() → D {
    let D lo ← -1.28
    let D hi ← 1.27
    let D one ← 1
    let D neg_one ← -1
    return lo + hi + one + neg_one
}
main {
    let decimal[8, 2] a ← boundary<decimal[8, 2]>()
    print a
}
"#;
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(en_pack.clone());
    let mut fixture = crate::test_support::analyze_source_with_config(ok_source, config);
    assert!(
        fixture.success(),
        "boundary template analysis failed: {:?}",
        fixture.diagnostics
    );
    let result = super::specialize_with_options_and_locale(
        &mut fixture.hir.take().expect("typed HIR"),
        &fixture.resolver,
        &mut fixture.radix_lanes.clone(),
        &mut fixture.types.clone(),
        &mut fixture.interner.clone(),
        true,
        false,
        true,
        Some(&en_pack),
        &fixture.local_constant_facts,
    );
    assert!(result.is_ok(), "boundary specialization failed: {result:?}");
}

/// Assert both routes over a conversion body: the direct spelling in a concrete
/// function, and the forwarded spelling in a generic template specialized through
/// a concrete call. `Ok(())` demands acceptance; `Err(id)` demands that every
/// route refusing the row refuses with that diagnostic.
fn assert_word_list_row_verdict(
    label: &str,
    body: &str,
    param_ty: &str,
    ret: &str,
    generic_param: &str,
    generic_ty: &str,
    expected: Result<(), DiagnosticId>,
) {
    use radix_target::Target;

    let en_pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("en pack");
    let make_config = || {
        let mut config = PassConfig::for_target(Target::MirClif);
        config.locale_pack = Some(en_pack.clone());
        config
    };
    let carries = |fixture: &crate::test_support::AnalyzedFixture, id: DiagnosticId| {
        fixture
            .diagnostics
            .iter()
            .any(|err| err.is_error() && err.diagnostic_id == Some(id))
    };

    // Direct route: the concrete spelling in a non-generic function.
    let direct_source =
        format!("fn call({param_ty} ws) → {ret} {{\n    return {body}\n}}\nmain {{\n}}\n");
    let direct = crate::test_support::analyze_source_with_config(&direct_source, make_config());
    match expected {
        Ok(()) => assert!(
            direct.success(),
            "{label}: direct refused: {:?}",
            direct.diagnostics
        ),
        Err(id) => assert!(
            carries(&direct, id),
            "{label}: direct expected {id:?}, got: {:?}",
            direct.diagnostics
        ),
    }

    // Forwarded route: the generic template, then its concrete instance.
    let forwarded_source = format!(
        "fn conv<{generic_param}>({generic_ty} ws) → {ret} {{\n    return {body}\n}}\nfn call({param_ty} xs) → {ret} {{\n    return conv(xs)\n}}\nmain {{\n}}\n"
    );
    let mut forwarded =
        crate::test_support::analyze_source_with_config(&forwarded_source, make_config());
    if !forwarded.success() {
        // The generic template itself refuses the row; its diagnostic must match the
        // direct spelling's, so the forwarded route never weakens the direct verdict.
        if let Err(id) = expected {
            assert!(
                carries(&forwarded, id),
                "{label}: generic template expected {id:?}, got: {:?}",
                forwarded.diagnostics
            );
            return;
        }
        panic!(
            "{label}: generic template refused: {:?}",
            forwarded.diagnostics
        );
    }
    let result = super::specialize_with_options_and_locale(
        &mut forwarded.hir.take().expect("typed HIR"),
        &forwarded.resolver,
        &mut forwarded.radix_lanes.clone(),
        &mut forwarded.types.clone(),
        &mut forwarded.interner.clone(),
        true,
        true,
        true,
        Some(&en_pack),
        &forwarded.local_constant_facts,
    );
    match (expected, result) {
        (Ok(()), Ok(_)) => {}
        (Ok(()), Err(errors)) => {
            panic!("{label}: specialized instance refused: {errors:?}");
        }
        (Err(_), Ok(_)) => {
            panic!("{label}: specialized instance accepted a refused row");
        }
        (Err(id), Err(errors)) => assert!(
            errors.iter().any(|err| err.diagnostic_id == Some(id)),
            "{label}: specialization expected {id:?}, got {errors:?}"
        ),
    }
}

#[test]
fn word_param_list_buffer_rows_carry_the_direct_spelling_verdicts() {
    use radix_diagnostics::DiagnosticId;

    // Accepted rows: the words buffer row (`list<word N>` ↔ `list<b32>`, no `via`),
    // the wide words endian row (`list<word N>` (N ≥ 3) ↔ `list<b8>`, one endian
    // `via`), and the bits regroup rows for same-width and other multiple-of-8 peers.
    let accepted = [
        (
            "w4_to_b32",
            "ws ↦ list<b32>",
            "list<words[4]>",
            "list<b32>",
            "word W",
            "list<W>",
        ),
        (
            "w4_to_b8_via_be",
            "ws ↦ list<b8> via be",
            "list<words[4]>",
            "list<b8>",
            "word W",
            "list<W>",
        ),
        (
            "w2_to_b32",
            "ws ↦ list<b32>",
            "list<words[2]>",
            "list<b32>",
            "word W",
            "list<W>",
        ),
        (
            "w2_to_b8_via_be",
            "ws ↦ list<b8> via be",
            "list<words[2]>",
            "list<b8>",
            "word W",
            "list<W>",
        ),
        (
            "w4_identity",
            "ws ↦ list<words[4]>",
            "list<words[4]>",
            "list<words[4]>",
            "word W",
            "list<W>",
        ),
        (
            "w4_to_b16_via_le",
            "ws ↦ list<b16> via le",
            "list<words[4]>",
            "list<b16>",
            "word W",
            "list<W>",
        ),
        (
            "b32_to_w2_recovery",
            "ws ↦ list<words[2]> ⊥ []",
            "list<b32>",
            "list<words[2]>",
            "word W",
            "list<b32>",
        ),
        (
            "bits128_to_b32",
            "ws ↦ list<b32>",
            "list<bits[128]>",
            "list<b32>",
            "bits B",
            "list<B>",
        ),
        (
            "bits128_to_b8_via_le",
            "ws ↦ list<b8> via le",
            "list<bits[128]>",
            "list<b8>",
            "bits B",
            "list<B>",
        ),
    ];
    for (label, body, param_ty, ret, generic_param, generic_ty) in accepted {
        assert_word_list_row_verdict(
            label,
            body,
            param_ty,
            ret,
            generic_param,
            generic_ty,
            Ok(()),
        );
    }

    // Refused rows: both routes carry the direct spelling's diagnostic, whether the
    // generic template refuses the clause itself or specialization judges the
    // concrete instance (the `bits B` row defers its clause to the instance).
    let refused = [
        (
            "w4_to_b8_no_via",
            "ws ↦ list<b8>",
            "list<words[4]>",
            "list<b8>",
            "word W",
            "list<W>",
            DiagnosticId::BitsViaClauseRequired,
        ),
        (
            "w4_to_b32_via_le",
            "ws ↦ list<b32> via le",
            "list<words[4]>",
            "list<b32>",
            "word W",
            "list<W>",
            DiagnosticId::BitsViaClauseNotAllowed,
        ),
        (
            "w4_to_b16_no_via",
            "ws ↦ list<b16>",
            "list<words[4]>",
            "list<b16>",
            "word W",
            "list<W>",
            DiagnosticId::BitsViaClauseRequired,
        ),
        (
            "bits128_to_b8_no_via",
            "ws ↦ list<b8>",
            "list<bits[128]>",
            "list<b8>",
            "bits B",
            "list<B>",
            DiagnosticId::BitsViaClauseRequired,
        ),
    ];
    for (label, body, param_ty, ret, generic_param, generic_ty, id) in refused {
        assert_word_list_row_verdict(
            label,
            body,
            param_ty,
            ret,
            generic_param,
            generic_ty,
            Err(id),
        );
    }
}

#[test]
fn word_param_corpus_case_specializes_clean_on_the_clif_target() {
    use radix_target::Target;

    let case = include_str!("../../../../corpus/behavior/word-param/accept-word-param/main.fab");
    let source = case
        .split_once("+++ faber\n")
        .expect("corpus case carries a faber section")
        .1
        .lines()
        .map(str::trim_end)
        .collect::<Vec<_>>()
        .join("\n");
    let en_pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("en pack");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(en_pack.clone());
    let mut fixture = crate::test_support::analyze_source_with_config(&source, config);
    assert!(
        fixture.success(),
        "template analysis failed: {:?}",
        fixture.diagnostics
    );
    let result = super::specialize_with_options_and_locale(
        &mut fixture.hir.take().expect("typed HIR"),
        &fixture.resolver,
        &mut fixture.radix_lanes.clone(),
        &mut fixture.types.clone(),
        &mut fixture.interner.clone(),
        true,
        true,
        true,
        Some(&en_pack),
        &fixture.local_constant_facts,
    );
    assert!(
        result.is_ok(),
        "word-generic buffer rows must specialize cleanly: {result:?}"
    );
}

#[test]
fn narrow_and_wide_integer_param_instances_upgrade_out_of_i64_intermediates() {
    let mut fixture = analyze_source_for_target_la(
        r#"
functio midpoint_s<signatus I>(I a, I b) → I {
    redde (a + b) / 2
}

functio midpoint_u<insignatus U>(U a, U b) → U {
    redde (a + b) / 2
}

functio mul_div_s<signatus I>(I a, I b, I c) → I {
    redde (a * b * c) / (a * b)
}

functio cube_div_u<insignatus U>(U a) → U {
    redde (a * a * a) / (a * a)
}

incipit {
    sit i8 s8 ← 1 ↦ i8
    sit i32 s32 ← 1 ↦ i32
    sit i64 s64 ← 1 ↦ i64
    sit u8 u8v ← 1 ↦ u8
    sit u32 u32v ← 1 ↦ u32
    sit u64 u64v ← 1 ↦ u64
    nota midpoint_s(s8, s8)
    nota midpoint_s(s32, s32)
    nota midpoint_s(s64, s64)
    nota midpoint_u(u8v, u8v)
    nota midpoint_u(u32v, u32v)
    nota midpoint_u(u64v, u64v)
    nota mul_div_s(s32, s32, s32)
    nota cube_div_u(u32v)
}
"#,
        Target::MirClif,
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
        &fixture.local_constant_facts,
    )
    .expect("numeric_specialize succeeds");

    let binary_types = |fn_name: &str| -> Vec<radix_types::Type> {
        let func = hir
            .items
            .iter()
            .find_map(|item| match &item.kind {
                HirItemKind::Function(func) if interner.resolve(func.name) == fn_name => {
                    Some(func.as_ref())
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing specialized function {fn_name}"));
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
        binary_types("midpoint_s__i8"),
        vec![int_ty.clone(), int_ty.clone()]
    );
    assert_eq!(
        binary_types("midpoint_s__i32"),
        vec![int_ty.clone(), int_ty.clone()]
    );
    assert_eq!(
        binary_types("midpoint_s__i64"),
        vec![inf_ty.clone(), inf_ty.clone()]
    );
    assert_eq!(
        binary_types("midpoint_u__u8"),
        vec![int_ty.clone(), int_ty.clone()]
    );
    assert_eq!(
        binary_types("midpoint_u__u32"),
        vec![int_ty.clone(), int_ty.clone()]
    );
    assert_eq!(
        binary_types("midpoint_u__u64"),
        vec![inf_ty.clone(), inf_ty.clone()]
    );

    // In `((a * b) * c) / (a * b)` at i32 (pre-order: `/`, `(a*b)*c`, `a*b`, `a*b`):
    // `a * b` fits i64, while `(a * b) * c` and the outer `/` exceed i64 and upgrade to `inf`.
    assert_eq!(
        binary_types("mul_div_s__i32"),
        vec![inf_ty.clone(), inf_ty.clone(), int_ty.clone(), int_ty]
    );
    // In `((a * a) * a) / (a * a)` at u32: `u32 * u32` already exceeds `i64::MAX`, so all
    // four binary ops upgrade to `inf`.
    assert_eq!(
        binary_types("cube_div_u__u32"),
        vec![inf_ty.clone(), inf_ty.clone(), inf_ty.clone(), inf_ty]
    );
}

#[test]
fn integer_generic_kernel_widens_narrow_witnesses_to_i64_without_inf_envelope() {
    let mut fixture = analyze_source_for_target_la(
        r#"
@ publica
@ nucleum
functio k_add<signatus I, magnitudo N>(
    I alpha,
    tensor<I, [N]> x,
    varia tensor<I, [N]> out
) → vacuum {
    itera ex x apud [i] filum lane sit xi {
        out[[i]] ← alpha + xi
    }
}

@ publica
@ nucleum
functio k_mid<signatus I, magnitudo N>(
    I alpha,
    tensor<I, [N]> x,
    varia tensor<I, [N]> out
) → vacuum {
    itera ex x apud [i] filum lane sit xi {
        out[[i]] ← (alpha + xi) / 2
    }
}

incipit {
    sit magnitudo N ← 2
    sit lista<i64> xs ← [1 ↦ i64, 2 ↦ i64]
    sit tensor<i64, [magnitudo N]> x ← xs ↦ tensor<i64, [magnitudo N]>
    varia tensor<i64, [magnitudo N]> out ← xs ↦ tensor<i64, [magnitudo N]>
    sit i64 a ← 2 ↦ i64
    k_add(a, x, varia out)

    sit lista<i8> xs8 ← [127 ↦ i8, 127 ↦ i8]
    sit tensor<i8, [magnitudo N]> x8 ← xs8 ↦ tensor<i8, [magnitudo N]>
    varia tensor<i8, [magnitudo N]> out8 ← xs8 ↦ tensor<i8, [magnitudo N]>
    sit i8 a8 ← 127 ↦ i8
    k_mid(a8, x8, varia out8)
}
"#,
        Target::HirRust,
    );
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let mut hir = fixture.hir.take().expect("typed HIR");
    let mut lanes = fixture.radix_lanes.clone();
    let mut types = fixture.types.clone();
    let mut interner = fixture.interner.clone();

    specialize_with_kernels(
        &mut hir,
        &fixture.resolver,
        &mut lanes,
        &mut types,
        &mut interner,
        true,
        &fixture.local_constant_facts,
    )
    .expect("specialize_with_kernels succeeds");

    let collect_bin_types = |prefix: &str| -> (bool, Vec<Type>) {
        let kernel = hir
            .items
            .iter()
            .find_map(|item| match &item.kind {
                HirItemKind::Function(func) if interner.resolve(func.name).starts_with(prefix) => {
                    Some(func.as_ref())
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing specialized kernel {prefix}"));
        struct Inspector<'a> {
            types: &'a TypeTable,
            found_inf: bool,
            bins: Vec<Type>,
        }
        impl HirVisitor for Inspector<'_> {
            fn visit_expr(&mut self, expr: &HirExpression) {
                if let Some(ty) = expr.ty {
                    if matches!(
                        self.types.get(ty),
                        Type::SizedNumeric(
                            radix_types::Primitive::Int,
                            radix_types::NumericWidth::Inf
                        )
                    ) {
                        self.found_inf = true;
                    }
                    if matches!(expr.kind, HirExpressionKind::Binary(..)) {
                        self.bins.push(self.types.get(ty).clone());
                    }
                }
                walk_expr(self, expr);
            }
        }
        let mut inspector = Inspector {
            types: &types,
            found_inf: false,
            bins: Vec::new(),
        };
        inspector.visit_function(kernel);
        (inspector.found_inf, inspector.bins)
    };

    let (add_has_inf, _) = collect_bin_types("k_add__");
    assert!(
        !add_has_inf,
        "specialized i64 kernel must not introduce inf arithmetic"
    );

    let (mid_has_inf, mid_bins) = collect_bin_types("k_mid__");
    assert!(
        !mid_has_inf,
        "specialized i8 kernel must not introduce inf arithmetic"
    );
    let int_ty = Type::Primitive(radix_types::Primitive::Int);
    assert_eq!(
        mid_bins,
        vec![int_ty.clone(), int_ty],
        "narrow i8 kernel must preserve i64 intermediate widening for (alpha + xi) / 2"
    );
}

#[test]
fn bits_widening_generic_specialization_preserves_direction() {
    let en_pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap();
    for (source_width, target_width, accepted) in [(8, 32, true), (16, 8, false), (32, 64, true)] {
        let source = format!(
            r#"
fn widen<bits B, unsigned U>(B x) → U {{ return x ↦ U }}
main {{ let bits[{source_width}] x ← 0
    let unsigned[{target_width}] y ← widen<bits[{source_width}], unsigned[{target_width}]>(x)
    print y }}
"#
        );
        let mut config = PassConfig::for_target(Target::MirClif);
        config.locale_pack = Some(en_pack.clone());
        let mut fixture = crate::test_support::analyze_source_with_config(&source, config);
        assert!(fixture.success(), "template: {:?}", fixture.diagnostics);
        let result = super::specialize_with_options_and_locale(
            &mut fixture.hir.take().unwrap(),
            &fixture.resolver,
            &mut fixture.radix_lanes.clone(),
            &mut fixture.types.clone(),
            &mut fixture.interner.clone(),
            true,
            false,
            true,
            Some(&en_pack),
            &fixture.local_constant_facts,
        );
        if accepted {
            assert!(result.is_ok(), "{result:?}");
        } else {
            assert!(
                result
                    .unwrap_err()
                    .iter()
                    .any(|e| e.diagnostic_id == Some(DiagnosticId::BitsConversionWidthMismatch))
            );
        }
    }
}

#[test]
fn bits_to_numerus_generic_failure_is_judged_per_instance() {
    let en_pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap();
    for (template, width, accepted) in [
        (
            "fn widen<bits B>(B x) → signed {{ return x ↦ signed }}",
            8,
            true,
        ),
        (
            "fn widen<bits B>(B x) → signed {{ return x ↦ signed }}",
            63,
            true,
        ),
        (
            "fn widen<bits B>(B x) → signed {{ return x ↦ signed }}",
            64,
            false,
        ),
        (
            "fn widen<bits B>(B x) → signed ⇥ string {{ return x ↦ signed }}",
            64,
            true,
        ),
        (
            "fn widen<bits B>(B x) → signed {{ return (x ↦ signed ⊥ 0) }}",
            64,
            true,
        ),
        (
            "fn widen<bits B>(B x) → signed {{ do {{ return x ↦ signed }} catch err {{ return 0 }} }}",
            64,
            true,
        ),
    ] {
        let source = format!(
            "{template}\nmain {{ let bits[{width}] x ← 200\n    let signed y ← widen<bits[{width}]>(x)\n    print y }}\n"
        );
        let mut config = PassConfig::for_target(Target::MirClif);
        config.locale_pack = Some(en_pack.clone());
        let mut fixture = crate::test_support::analyze_source_with_config(&source, config);
        assert!(fixture.success(), "template: {:?}", fixture.diagnostics);
        let result = super::specialize_with_options_and_locale(
            &mut fixture.hir.take().unwrap(),
            &fixture.resolver,
            &mut fixture.radix_lanes.clone(),
            &mut fixture.types.clone(),
            &mut fixture.interner.clone(),
            true,
            false,
            true,
            Some(&en_pack),
            &fixture.local_constant_facts,
        );
        if accepted {
            assert!(result.is_ok(), "{source}\n{result:?}");
        } else {
            let errors = result.expect_err(&format!("{source}\nmust be refused"));
            assert!(
                errors.iter().any(|e| e.is_error()
                    && e.diagnostic_id == Some(DiagnosticId::FailableConversionRequiresHandler)),
                "{source}\n{errors:?}"
            );
        }
    }
}
