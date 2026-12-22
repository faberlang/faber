//! Explicit type arguments at function and method call sites.

use radix_diagnostics::{DiagnosticArg, DiagnosticId};

fn compile(source: &str) -> crate::test_support::AnalyzedFixture {
    crate::test_support::analyze_source_la(source)
}

fn rejects_with_id_and_args(source: &str, expected: DiagnosticId, args: &[DiagnosticArg]) {
    crate::test_support::assert_rejects_with_id_and_args_la(source, expected, args);
}

#[test]
fn mixed_hole_first_param_is_bare_integer() {
    let unit = crate::test_support::analyze_ok_la(
        r#"functio both<A, B>(A a, B b) → A {
    redde a
}

incipit {
    sit _ x ← both<_, textus>(1, "k")
    nota x
}"#,
    );
    let tys = crate::test_support::entry_local_tys(&unit);
    assert_eq!(tys.len(), 1);
    assert!(
        matches!(
            unit.types.get(tys[0]),
            crate::Type::Primitive(crate::Primitive::Int)
        ),
        "both<_, textus>(1, \"k\") must solve A to bare integer, got {:?}",
        unit.types.get(tys[0])
    );
}

#[test]
fn mixed_hole_second_param_solves_from_argument() {
    let unit = crate::test_support::analyze_ok_la(
        r#"functio both<A, B>(A a, B b) → B {
    redde b
}

incipit {
    sit _ x ← both<signatus, _>(1, "k")
    nota x
}"#,
    );
    let tys = crate::test_support::entry_local_tys(&unit);
    assert_eq!(tys.len(), 1);
    assert!(
        matches!(
            unit.types.get(tys[0]),
            crate::Type::Primitive(crate::Primitive::String)
        ),
        "both<signatus, _>(1, \"k\") must solve B to textus, got {:?}",
        unit.types.get(tys[0])
    );
}

#[test]
fn constrained_generic_call_hole_rejects_after_solve() {
    rejects_with_id_and_args(
        r"@ radix typus T in textus lista<textus> lista<b8>
functio load<T>(T value) → T {
    redde value
}

incipit {
    sit signatus n ← load<_>(1)
    nota n
}",
        DiagnosticId::GenericTypeArgDomain,
        &[
            DiagnosticArg::new("rejected", "signatus"),
            DiagnosticArg::new("param", "T"),
            DiagnosticArg::new("accepted", "textus, lista<b8>, lista<textus>"),
        ],
    );
}

#[test]
fn explicit_hole_and_omitted_list_share_return_type_id() {
    let source = r"functio id<T>(T x) → T {
    redde x
}

incipit {
    sit _ a ← id<_>(42)
    sit _ b ← id(42)
    nota a
    nota b
}";
    let unit = crate::test_support::analyze_source_la(source);
    assert!(
        !unit.diagnostics.iter().any(crate::SemanticError::is_error),
        "diagnostics: {:?}",
        unit.diagnostics
    );
    let entry = unit
        .hir
        .as_ref()
        .expect("hir")
        .entry
        .as_ref()
        .expect("incipit");
    let tys: Vec<_> = entry
        .statements
        .iter()
        .filter_map(|stmt| match &stmt.kind {
            radix_hir::HirStatementKind::Local(local) => local.ty,
            _ => None,
        })
        .collect();
    assert_eq!(tys.len(), 2, "expected two locals");
    assert_eq!(
        tys[0],
        tys[1],
        "id<_>(42) and id(42) must share a TypeId, got {:?} vs {:?}",
        unit.types.get(tys[0]),
        unit.types.get(tys[1])
    );
}

#[test]
fn constrained_generic_call_rejects_unsupported_explicit_type_arg() {
    rejects_with_id_and_args(
        r"@ radix typus T in textus lista<textus> lista<b8>
functio load<T>(T value) → T {
    redde value
}

incipit {
    sit signatus n ← load<signatus>(1)
    nota n
}",
        DiagnosticId::GenericTypeArgDomain,
        &[
            DiagnosticArg::new("rejected", "signatus"),
            DiagnosticArg::new("param", "T"),
            DiagnosticArg::new("accepted", "textus, lista<b8>, lista<textus>"),
        ],
    );
}

#[test]
fn constrained_generic_call_rejects_unsupported_inferred_type_arg() {
    rejects_with_id_and_args(
        r"@ radix typus T in textus lista<textus> lista<b8>
functio load<T>(T value) → T {
    redde value
}

incipit {
    sit signatus n ← load(1)
    nota n
}",
        DiagnosticId::GenericTypeArgDomain,
        &[
            DiagnosticArg::new("rejected", "signatus"),
            DiagnosticArg::new("param", "T"),
            DiagnosticArg::new("accepted", "textus, lista<b8>, lista<textus>"),
        ],
    );
}

#[test]
fn braced_radix_typus_rejects_empty_allowed_domain_even_when_unused() {
    rejects_with_id_and_args(
        r#"@ radix { param = T }
functio load<T>(T value) → T {
    redde value
}

incipit {
    nota "unused"
}"#,
        DiagnosticId::SemanticEmptyRadixTypeDomain,
        &[
            DiagnosticArg::new("annotation", "@ radix typus"),
            DiagnosticArg::new("radix_typus_braced", "@ faber { param = T, allowed = i32 }"),
        ],
    );
}

#[test]
fn explicit_generic_call_rejects_unknown_callee() {
    rejects_with_id_and_args(
        r#"functio box(ignotum v) → ignotum {
    redde v
}

incipit {
    sit ignotum callee ← box(1)
    callee<textus>("a")
}"#,
        DiagnosticId::DynamicCalleeTypeArgs,
        &[],
    );
}

#[test]
fn explicit_generic_call_rejects_inferred_callee() {
    rejects_with_id_and_args(
        r"incipit {
    varia _ callee
    callee<textus>(1)
}",
        DiagnosticId::InferredCalleeTypeArgs,
        &[],
    );
}

#[test]
fn explicit_generic_call_rejects_unknown_receiver_method() {
    rejects_with_id_and_args(
        r"functio box(ignotum v) → ignotum {
    redde v
}

incipit {
    sit ignotum receiver ← box(1)
    receiver.meth<textus>()
}",
        DiagnosticId::DynamicReceiverMethodTypeArgs,
        &[],
    );
}

#[test]
fn explicit_generic_call_rejects_inferred_receiver_method() {
    rejects_with_id_and_args(
        r"incipit {
    varia _ receiver
    receiver.meth<textus>()
}",
        DiagnosticId::MethodCallTypeArgs,
        &[],
    );
}

#[test]
fn explicit_generic_call_rejects_intrinsic_method_type_args() {
    rejects_with_id_and_args(
        r"incipit {
    sit lista<signatus> xs ← [1, 2, 3]
    sit _ n ← xs.longitudo<textus>()
}",
        DiagnosticId::IntrinsicMethodTypeArgs,
        &[],
    );
}

#[test]
fn stream_input_rejects_more_than_one_payload_type_arg() {
    rejects_with_id_and_args(
        r#"incipit {
    sit sermo s ← ad 'runtime:echo' ("salve")
    sit _ frames ← s.tuus<textus, signatus>()
}"#,
        DiagnosticId::StreamViewPayloadTypeArgCount,
        &[DiagnosticArg::new("method", "sermo.tuus")],
    );
}

#[test]
fn stream_output_rejects_more_than_one_payload_type_arg() {
    rejects_with_id_and_args(
        r#"incipit {
    sit sermo s ← ad 'runtime:echo' ("salve")
    sit _ sink ← s.meus<textus, signatus>()
}"#,
        DiagnosticId::StreamViewPayloadTypeArgCount,
        &[DiagnosticArg::new("method", "sermo.meus")],
    );
}

// ---------------------------------------------------------------------------
// KPC-SEM — imported namespace generic calls (spike1 shape).
//
// `gradus:math`'s `add<size M, size N>` exports through a file interface whose
// callable carries the DFV2-3 device contract (`@ kernel @ publica`). The
// consumer's `math.add(a, b)` must resolve to that canonical imported `FuncSig`
// and solve concrete type/shape witnesses from the arguments and the expected
// result — never fall through the dynamic/`ignotum` route.

use std::collections::BTreeMap;

use crate::file_interface::{
    FileExport, FileExportKind, InterfaceBodyChannel, InterfaceCallable, InterfaceDeviceContract,
    InterfaceDeviceRole, InterfaceDeviceVisibility, InterfaceIndexSnapshot, InterfaceParam,
    InterfaceTypeSnapshot,
};

use crate::passes::visibility_annotation::VisibilityTier;

fn math_namespace_interface() -> crate::file_interface::FileInterface {
    let f32_elem = Box::new(InterfaceTypeSnapshot::SizedNumeric(
        crate::Primitive::Float,
        radix_types::NumericWidth::F32,
    ));
    let shape_mn = InterfaceIndexSnapshot::Tuple(vec![
        InterfaceIndexSnapshot::Param("M".to_owned()),
        InterfaceIndexSnapshot::Param("N".to_owned()),
    ]);
    let tensor_mn = InterfaceTypeSnapshot::Tensor(f32_elem.clone(), shape_mn.clone());
    let mut interface = crate::file_interface::FileInterface::new();
    interface.insert(FileExport {
        name: "add".to_owned(),
        kind: FileExportKind::Function(InterfaceCallable {
            mutates_receiver: Some(false),
            type_params: vec![
                crate::file_interface::InterfaceCallableParam {
                    domain: None,
                    domain_named: false,
                    name: "M".to_owned(),
                    kind: radix_syntax::GenericParamKind::Size,
                    constraint: crate::file_interface::InterfaceTypeParamConstraint::Any,
                    default: None,
                },
                crate::file_interface::InterfaceCallableParam {
                    domain: None,
                    domain_named: false,
                    name: "N".to_owned(),
                    kind: radix_syntax::GenericParamKind::Size,
                    constraint: crate::file_interface::InterfaceTypeParamConstraint::Any,
                    default: None,
                },
            ],
            params: vec![
                InterfaceParam {
                    ty: tensor_mn.clone(),
                    mode: crate::SemanticParamMode::Owned,
                    optional: false,
                    sponte: false,
                    axis: false,
                    has_default: false,
                },
                InterfaceParam {
                    ty: tensor_mn.clone(),
                    mode: crate::SemanticParamMode::Owned,
                    optional: false,
                    sponte: false,
                    axis: false,
                    has_default: false,
                },
            ],
            ret: Box::new(tensor_mn),
            err: None,
            is_async: false,
            is_generator: false,
            // DFV2-3: an exported `@ kernel @ publica` declaration carries its
            // device contract on the callable. Typing must survive the fact.
            tensor_edge_policy_requirements: Vec::new(),
            eligibility: None,
            device: Some(InterfaceDeviceContract {
                role: InterfaceDeviceRole::Kernel,
                visibility: InterfaceDeviceVisibility::Public,
                body: InterfaceBodyChannel::Source,
            }),
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        }),
    });
    interface
}

fn analyze_math_consumer(source: &str) -> crate::test_support::AnalyzedFixture {
    crate::test_support::analyze_source_with_import_contract_la(
        source,
        BTreeMap::from([(
            "math".to_owned(),
            BTreeMap::from([("add".to_owned(), VisibilityTier::Public)]),
        )]),
        BTreeMap::from([("math".to_owned(), math_namespace_interface())]),
    )
}

#[test]
fn imported_namespace_generic_call_types_concrete_result() {
    struct CallTypeCollector {
        tys: Vec<Option<crate::TypeId>>,
    }
    impl radix_hir::visit::HirVisitor for CallTypeCollector {
        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            if matches!(
                expr.kind,
                radix_hir::HirExpressionKind::MethodCall(..)
                    | radix_hir::HirExpressionKind::Call(..)
            ) {
                self.tys.push(expr.ty);
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    // spike1 shape: concrete tensor params and expected result around the
    // imported size-generic `math.add`. Must typecheck the concrete
    // `tensor<f32, [4, 8]>` result instead of SEM010/IGNOTUM.
    let mut unit = analyze_math_consumer(
        r#"importa ex "./math" math

functio _probe(tensor<f32, [4, 8]> a, tensor<f32, [4, 8]> b) → tensor<f32, [4, 8]> {
    redde math.add(a, b)
}"#,
    );
    assert!(
        unit.is_ok(),
        "imported generic wrapper should analyze green: {:?}",
        unit.diagnostics
    );

    // The resolved canonical signature is the imported one, not a method on
    // the receiver value or an ignotum escape.
    let math = unit.interner.intern("math");
    let add = unit.interner.intern("add");
    let sig = unit
        .resolver
        .namespace_file_function_canonical(math, add)
        .expect("canonical imported add signature");
    assert_eq!(sig.type_params.len(), 2, "add stays size-generic");

    // The call's recorded type is the concrete solved result.
    let mut collector = CallTypeCollector { tys: Vec::new() };
    radix_hir::visit::walk_program(&mut collector, unit.hir.as_ref().expect("hir"));
    let call_ty = collector
        .tys
        .last()
        .copied()
        .flatten()
        .expect("math.add call type recorded");
    let name_of = |def_id| {
        unit.resolver.get_symbol(def_id).map_or_else(
            || format!("{def_id:?}"),
            |symbol| unit.interner.resolve(symbol.name).to_owned(),
        )
    };
    let shown = crate::format_faber_type(call_ty, &unit.types, &unit.interner, &name_of);
    assert_eq!(
        shown, "tensor<f32, [4, 8]>",
        "imported generic call must solve the concrete result shape"
    );
    assert!(
        !matches!(
            unit.types.get(call_ty),
            crate::Type::Primitive(crate::Primitive::Unknown)
        ),
        "imported generic call must not fall through the ignotum route"
    );
}

#[test]
fn imported_namespace_generic_call_host_expected_control() {
    // Control E shape: the same imported call inside a host entry with a
    // concrete annotation — proves the repair is not device-context-only.
    let unit = analyze_math_consumer(
        r#"importa ex "./math" math

incipit {
    sit tensor<f32, [4, 8]> a ← vacua
    sit tensor<f32, [4, 8]> b ← vacua
    sit tensor<f32, [4, 8]> r ← math.add(a, b)
    nota r
}"#,
    );
    assert!(
        unit.is_ok(),
        "host-context imported generic call should analyze green: {:?}",
        unit.diagnostics
    );
    let tys = crate::test_support::entry_local_tys(&unit);
    assert_eq!(tys.len(), 3, "a, b, r locals");
    let name_of = |def_id| {
        unit.resolver.get_symbol(def_id).map_or_else(
            || format!("{def_id:?}"),
            |symbol| unit.interner.resolve(symbol.name).to_owned(),
        )
    };
    let shown = crate::format_faber_type(tys[2], &unit.types, &unit.interner, &name_of);
    assert_eq!(shown, "tensor<f32, [4, 8]>");
}

#[test]
fn imported_namespace_generic_call_binds_explicit_size_args() {
    // Control F repaired: explicit size witnesses on the imported generic
    // callee instantiate instead of tripping the dynamic-receiver rejection
    // the ignotum route produced.
    let unit = analyze_math_consumer(
        r#"importa ex "./math" math

functio _probe(tensor<f32, [4, 8]> a, tensor<f32, [4, 8]> b) → tensor<f32, [4, 8]> {
    redde math.add<magnitudo 4, magnitudo 8>(a, b)
}"#,
    );
    assert!(
        unit.is_ok(),
        "explicit magnitudo witnesses on the imported generic call should analyze green: {:?}",
        unit.diagnostics
    );
}

#[test]
fn imported_namespace_generic_call_rejects_incompatible_shape() {
    // Genuinely incompatible witnesses stay fail-closed with the existing
    // argument mismatch diagnostic.
    let unit = analyze_math_consumer(
        r#"importa ex "./math" math

functio _bad(tensor<f32, [4, 8]> a, tensor<f32, [2, 2]> b) → tensor<f32, [4, 8]> {
    redde math.add(a, b)
}"#,
    );
    assert!(
        !unit.is_ok(),
        "mismatched shape witness must fail: {:?}",
        unit.diagnostics
    );
    assert!(
        unit.diagnostics.iter().any(|diag| diag.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch)),
        "expected argument_type_mismatch, got: {:?}",
        unit.diagnostics
    );
}

#[test]
fn imported_namespace_unknown_member_stays_fail_closed() {
    // An unresolved namespace callee keeps its existing diagnostic; the
    // generic repair must not make unknown exports permissive.
    let unit = analyze_math_consumer(
        r#"importa ex "./math" math

functio _probe(tensor<f32, [4, 8]> a, tensor<f32, [4, 8]> b) → tensor<f32, [4, 8]> {
    redde math.sub(a, b)
}"#,
    );
    assert!(
        !unit.is_ok(),
        "unknown namespace member must fail: {:?}",
        unit.diagnostics
    );
    assert!(
        unit.diagnostics.iter().any(|diag| diag.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::NamespaceMissingExport)),
        "expected namespace_missing_export, got: {:?}",
        unit.diagnostics
    );
}

#[test]
fn assigned_import_namespace_alias_is_not_a_dynamic_callee() {
    let unit = analyze_math_consumer(
        r#"importa ex "./math" math

incipit {
    varia ignotum alias ← 0
    alias ← math
    alias()
}"#,
    );
    assert!(
        unit.diagnostics.iter().any(|diag| diag.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::NamespaceNotCallable)),
        "a namespace assigned into a local must stay non-callable, got: {:?}",
        unit.diagnostics
    );
}

#[test]
fn namespace_call_without_import_surface_keeps_bare_driver_leniency() {
    // KPC-SEM boundary control: with no import contract at all (bare driver
    // mode, `AnalyzeRequest::default()`), an import binding has no surface and
    // its member calls keep the pinned permissive typing — the empty-contract
    // leniency `module_analysis_does_not_derive_contracts_from_path_name`
    // pins. The fail-closed repair for a resolvable-but-unusable import is
    // driver-owned (the import graph must propagate the target failure), not a
    // semantic guess from an absent contract. This test pins that the generic
    // repair does not turn contract absence into hard errors.
    let unit = crate::test_support::analyze_source_with_import_contract_la(
        r#"importa ex "./math" math

functio _probe(tensor<f32, [4, 8]> a, tensor<f32, [4, 8]> b) → tensor<f32, [4, 8]> {
    sit ignotum r ← math.add(a, b)
    redde a
}"#,
        BTreeMap::new(),
        BTreeMap::new(),
    );
    assert!(
        unit.is_ok(),
        "contract absence must stay permissive (bare-driver leniency): {:?}",
        unit.diagnostics
    );
}

#[test]
fn unknown_value_receiver_method_keeps_dynamic_route() {
    // Ordinary unknown callees stay on their existing diagnostics: an
    // ignotum-typed VALUE receiver (not an import namespace) keeps the
    // documented escape, including its explicit-type-args rejection.
    rejects_with_id_and_args(
        r"functio box(ignotum v) → ignotum {
    redde v
}

incipit {
    sit ignotum receiver ← box(1)
    receiver.meth<textus>()
}",
        DiagnosticId::DynamicReceiverMethodTypeArgs,
        &[],
    );
}

// --- spread argument checked once ---

#[test]
fn spread_argument_diagnostic_is_reported_once() {
    let count = |source: &str| {
        compile(source)
            .diagnostics
            .iter()
            .filter(|diag| {
                diag.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::SemanticStringOperandsRequired011)
            })
            .count()
    };
    let spread = count(
        r#"functio duo(signatus a, signatus b) → signatus {
    redde a + b
}

incipit {
    sit signatus n ← duo(sparge (1 + "a"))
    nota n
}"#,
    );
    let plain = count(
        r#"functio duo(signatus a, signatus b) → signatus {
    redde a + b
}

incipit {
    sit signatus n ← duo((1 + "a"), 2)
    nota n
}"#,
    );
    assert_eq!(plain, 1, "control: one diagnostic for the plain call");
    assert_eq!(spread, 1, "spread argument must be checked once");
}

// ---------------------------------------------------------------------------
// A-03 residual: the inferred call form (no explicit type arguments) must bind
// the type parameter through every container shape the explicit form already
// binds. `substitute_type_params` rewrites `T` to a fresh inference hole
// inside the declared container; `unify_with_policy` then has to walk the
// element (and capacity) slots, exactly as the `lista<T>` arm does.

#[test]
fn return_only_size_parameter_reports_its_name() {
    rejects_with_id_and_args(
        r"functio make<magnitudo N>() → tensor<f32, N> {
    redde vacua
}
incipit {
    make()
}",
        DiagnosticId::CannotInferSizeParam,
        &[DiagnosticArg::new("param", "N")],
    );
    let _ = crate::test_support::analyze_ok_la(
        r"functio make<magnitudo N>() → tensor<f32, N> {
    redde vacua
}
incipit {
    make<magnitudo 8>()
}",
    );
}

#[test]
fn multiple_return_only_size_parameters_report_each_name() {
    let source = r"functio make<magnitudo Rows, magnitudo Cols>() → tensor<f32, [Rows, Cols]> {
    redde vacua
}
incipit {
    make()
}";
    for param in ["Rows", "Cols"] {
        rejects_with_id_and_args(
            source,
            DiagnosticId::CannotInferSizeParam,
            &[DiagnosticArg::new("param", param)],
        );
    }
}

#[test]
fn size_mentioned_in_parameter_keeps_shape_diagnostic_when_unbound() {
    rejects_with_id_and_args(
        r"functio take<magnitudo N>(tensor<f32, [N]> x) → signatus {
    redde 1
}
incipit {
    take(1)
}",
        DiagnosticId::CannotInferTensorShape,
        &[DiagnosticArg::new("param", "N")],
    );
}

#[test]
fn substituted_union_absorbs_never() {
    let unit = crate::test_support::analyze_ok_la(
        r#"functio value<T>(signatus x) → T ∪ signatus {
    redde x
}
incipit {
    sit _ x ← value<numquam>(1)
    nota x
}"#,
    );
    let tys = crate::test_support::entry_local_tys(&unit);
    assert!(
        matches!(
            unit.types.get(tys[0]),
            crate::Type::Primitive(crate::Primitive::Signed)
        ),
        "{:?}",
        unit.types.get(tys[0])
    );
}

#[test]
fn substituted_optional_bottom_is_none() {
    let unit = crate::test_support::analyze_ok_la(
        r#"functio value<T>(T ∪ nihil x) → T ∪ nihil {
    redde x
}
incipit {
    sit _ x ← value<numquam>(nulla)
    nota x
}"#,
    );
    let tys = crate::test_support::entry_local_tys(&unit);
    assert!(
        matches!(
            unit.types.get(tys[0]),
            crate::Type::Primitive(crate::Primitive::None)
        ),
        "{:?}",
        unit.types.get(tys[0])
    );
}

#[test]
fn substituted_union_keeps_optional_inhabited_member() {
    let unit = crate::test_support::analyze_ok_la(
        r#"functio value<T>(T ∪ signatus ∪ nihil x) → T ∪ signatus ∪ nihil {
    redde x
}
incipit {
    sit _ x ← value<numquam>(1)
    nota x
}"#,
    );
    let tys = crate::test_support::entry_local_tys(&unit);
    let crate::Type::Option(inner) = unit.types.get(tys[0]) else {
        panic!(
            "expected optional integer, got {:?}",
            unit.types.get(tys[0])
        );
    };
    assert!(matches!(
        unit.types.get(*inner),
        crate::Type::Primitive(crate::Primitive::Signed)
    ));
}

#[test]
fn substituted_union_of_two_bottoms_is_bottom() {
    let unit = crate::test_support::analyze_ok_la(
        r#"functio value<T, U>() → T ∪ U { itera ∞ { } }
incipit { sit _ x ← value<numquam, numquam>() }"#,
    );
    let tys = crate::test_support::entry_local_tys(&unit);
    assert!(
        matches!(
            unit.types.get(tys[0]),
            crate::Type::Primitive(crate::Primitive::Never)
        ),
        "{:?}",
        unit.types.get(tys[0])
    );
}

#[test]
fn inferred_generic_callback_return_uses_sibling_witness() {
    let _ = crate::test_support::analyze_ok_la(
        r"functio apply<T>(T value, (T) → T f) → T {
    redde f(value)
}
incipit {
    sit signatus result ← apply(1, functio (signatus x) ∴ x + 1)
    nota result
}",
    );
    let bad = compile(
        r"functio apply<T>(T value, (T) → T f) → T { redde f(value) }
incipit { sit signatus result ← apply(1, functio (bivalens x) ∴ x) nota result }",
    );
    assert!(
        bad.diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ClosureParameterTypeMismatch)),
        "{:?}",
        bad.diagnostics
    );
}
