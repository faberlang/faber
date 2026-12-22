use super::*;
use radix_module::diagnostics::DiagnosticId;
use radix_module::driver::{AnalyzeRequest, Config, ModuleImportContract, Session, analyze_source};
use radix_module::file_interface::{
    FileExportKind, InterfaceBodyChannel, InterfaceDeviceRole, InterfaceDeviceVisibility,
    InterfaceIndexSnapshot, InterfaceStructField, InterfaceTypeSnapshot,
};
use radix_module::semantic::Primitive;
use std::collections::BTreeMap;

fn analyze_with(config: Config, source: &str) -> radix_module::driver::AnalyzedModule {
    let session = Session::new(config);
    analyze_source(
        &session,
        "test.fab",
        source,
        AnalyzeRequest {
            cli_program: None,
            contract: ModuleImportContract {
                namespace_exports: BTreeMap::new(),
                file_interfaces: BTreeMap::new(),
                ..ModuleImportContract::default()
            },
        },
    )
    .expect("analysis must succeed")
}

fn analyze(source: &str) -> radix_module::driver::AnalyzedModule {
    analyze_with(
        Config::default()
            .with_latin_locale()
            .with_target(radix_module::codegen::Target::HirRust),
        source,
    )
}

#[test]
fn imported_json_struct_keeps_conversion_opt_in() {
    for annotated in [true, false] {
        let annotation = if annotated { "@ json {}" } else { "" };
        let producer = analyze(&format!(
            "@ publica\n{annotation}\ngenus Data {{ varia signatus value }}"
        ));
        let interface = extract_file_interface_with_identity(
            &producer,
            &["Data".to_owned()],
            "model.fab",
            None,
        )
        .expect("extract model interface");
        let consumer = analyze_source(
            &Session::new(
                Config::default()
                    .with_latin_locale()
                    .with_target(radix_module::codegen::Target::HirRust),
            ),
            "consumer.fab",
            r#"importa ex "model:types" model
functio encode(model.Data value) → json ⇥ textus { redde value ↦ json }
functio decode(json value) → model.Data ⇥ textus { redde value ↦ model.Data }
"#,
            AnalyzeRequest {
                cli_program: None,
                contract: ModuleImportContract {
                    file_interfaces: BTreeMap::from([("model".to_owned(), interface)]),
                    ..ModuleImportContract::default()
                },
            },
        );
        assert_eq!(
            consumer.is_ok(),
            annotated,
            "annotation={annotated}: {:?}",
            consumer.err()
        );
    }
}

#[test]
fn extract_file_interface_snapshots_public_exports() {
    let analysis = analyze(
        r"@ publica
functio salve(textus nomen) → textus {
    redde nomen
}

@ privata
functio hidden() → vacuum {
    tacet
}

@ publica
genus Persona {
    varia textus nomen
}

@ publica
implendum Loquax {
    functio loqui() → textus
}
",
    );
    let export_names = [
        "salve".to_owned(),
        "Persona".to_owned(),
        "Loquax".to_owned(),
    ];
    let interface =
        extract_file_interface_with_identity(&analysis, &export_names, "test.fab", None)
            .expect("extract interface");

    assert!(matches!(
        interface.exports.get("salve").map(|export| &export.kind),
        Some(FileExportKind::Function(_))
    ));
    assert!(matches!(
        interface.exports.get("Persona").map(|export| &export.kind),
        Some(FileExportKind::Struct(_))
    ));
    assert!(matches!(
        interface.exports.get("Loquax").map(|export| &export.kind),
        Some(FileExportKind::Interface(_))
    ));
    // Private exports never appear even when named.
    assert!(!interface.exports.contains_key("hidden"));
}

#[test]
fn extract_file_interface_round_trips_public_commune_fields() {
    let analysis = analyze(
        r"@ publica
        discretio ShapeError {
            @ commune
            textus message

            Incompatible,
            ElementMismatch { signatus expected signatus actual }
        }
        ",
    );
    let interface = extract_file_interface_with_identity(
        &analysis,
        &["ShapeError".to_owned()],
        "test.fab",
        None,
    )
    .expect("extract interface");

    let Some(FileExportKind::Enum(export)) = interface
        .exports
        .get("ShapeError")
        .map(|export| &export.kind)
    else {
        panic!("public enum export missing: {interface:?}");
    };
    assert_eq!(
        export.shared_fields,
        vec![InterfaceStructField {
            name: "message".to_owned(),
            ty: InterfaceTypeSnapshot::Primitive(Primitive::String),
            optional: false,
            required: true,
            default: None,
            modifier: None,
            visibility: radix_module::syntax::MemberVisibility::Public,
        }]
    );
    assert_eq!(export.variants.len(), 2);
    assert_eq!(export.variants[1].fields.len(), 2);

    analyze_source(
        &Session::new(
            Config::default()
                .with_latin_locale()
                .with_target(radix_module::codegen::Target::HirRust),
        ),
        "consumer.fab",
        r#"importa ex "shape:errors" shape

functio render(shape.ShapeError e) → textus {
    redde e.message
}
"#,
        AnalyzeRequest {
            cli_program: None,
            contract: ModuleImportContract {
                namespace_exports: BTreeMap::new(),
                file_interfaces: BTreeMap::from([("shape".to_owned(), interface.clone())]),
                ..ModuleImportContract::default()
            },
        },
    )
    .expect("commune field interface round trip");
}

#[test]
fn extract_file_interface_with_identity_sets_identity() {
    let analysis = analyze("functio salve() → vacuum { tacet }\n");
    let export_names = ["salve".to_owned()];
    let context = ExportIdentityContext {
        provider: "package".to_owned(),
        package: Some("demo".to_owned()),
        module_path: vec!["mod".to_owned()],
    };
    let interface =
        extract_file_interface_with_identity(&analysis, &export_names, "test.fab", Some(&context))
            .expect("extract interface");

    let identity = interface.identity.expect("identity set");
    assert_eq!(identity.provider, "package");
    assert_eq!(identity.package.as_deref(), Some("demo"));
    assert_eq!(identity.module_path, vec!["mod".to_owned()]);
}

#[test]
fn extract_callable_contracts_covers_only_public_functions() {
    let analysis = analyze(
        r"@ publica
functio open() → vacuum {
    tacet
}

@ privata
functio closed() → vacuum {
    tacet
}
",
    );
    let export_names = ["open".to_owned()];
    let contracts = extract_callable_contracts(&analysis, &export_names, "test.fab")
        .expect("extract contracts");

    assert_eq!(contracts.len(), 1);
    assert_eq!(contracts[0].name, "open");
    assert!(contracts[0].has_body);
}

#[test]
fn extract_callable_contracts_marks_bodyless_functions() {
    // Library interface analysis permits bodyless functions (bound by target
    // manifests, G4); the extracted contract carries that fact.
    let analysis = analyze_with(
        Config::default()
            .with_latin_locale()
            .with_target(radix_module::codegen::Target::HirRust)
            .with_bodyless_functions(),
        "functio salve() → textus\n",
    );
    let export_names = ["salve".to_owned()];
    let contracts = extract_callable_contracts(&analysis, &export_names, "test.fab")
        .expect("extract contracts");

    assert_eq!(contracts.len(), 1);
    assert!(!contracts[0].has_body);
}

#[test]
fn extract_callable_contracts_records_kernel_role() {
    let analysis = analyze(
        r"
@ publica
@ nucleum
functio helper(f32 x) → f32 {
    redde x
}
",
    );
    let contracts = extract_callable_contracts(&analysis, &["helper".to_owned()], "test.fab")
        .expect("extract fragment contract");
    assert_eq!(contracts.len(), 1);
    assert!(contracts[0].is_kernel);
    assert!(contracts[0].has_body);
}

#[test]
fn signature_only_export_does_not_need_a_fragment_specific_refusal() {
    let analysis = analyze_with(
        Config::default()
            .with_latin_locale()
            .with_target(radix_module::codegen::Target::HirRust)
            .with_bodyless_functions(),
        "@ publica\nfunctio helper(f32 x) → f32\n",
    );
    let contracts = extract_callable_contracts(&analysis, &["helper".to_owned()], "test.fab")
        .expect("extract bodyless callable");
    assert_eq!(contracts.len(), 1);
    assert!(!contracts[0].has_body);
}

/// N4b: the S0-G6 seam never runs the solver — it materializes what the
/// interface snapshot receives. A param that is still a hole at export time
/// (no type-pattern match solved it) remains unrepresentable and fails closed
/// with the named `interface_export_unrepresentable` issue; the solved-union
/// shape (`Type::Union`) materializes instead (see `file_interface_s0r1_test`
/// — the producer→consumer chain proves the round trip).
#[test]
fn unsolved_hole_param_export_fails_closed() {
    let analysis = analyze("functio probe(_ u) → vacuum { tacet }\n");
    let Err(diagnostic) =
        extract_file_interface_with_identity(&analysis, &["probe".to_owned()], "test.fab", None)
    else {
        panic!("an unsolved hole param must fail closed at the seam");
    };
    assert_eq!(
        diagnostic.diagnostic_id,
        Some(DiagnosticId::InterfaceExportUnrepresentable),
        "expected InterfaceExportUnrepresentable, got {diagnostic:?}"
    );
    assert!(
        diagnostic
            .args
            .iter()
            .any(|arg| arg.name == "reason" && arg.value.contains("InferenceTypeUnsupported")),
        "expected InferenceTypeUnsupported reason, got {diagnostic:?}"
    );
}

/// PKG-REP: an exported typed kernel twin — `@ nucleum`
/// `@ publica` with ordered `magnitudo` parameters and symbolic tensor-shape
/// witnesses — materializes as an `InterfaceCallable` through the package
/// export extraction path. The same-unit concrete caller keeps the DFV2-2
/// orphan admission silent so the extraction result is proven on both
/// partial and integrated trees; KPC-WIRE lands the library-cache device
/// parity this proof waited on, so the twin now carries its v2 contract.
#[test]
fn typed_kernel_twin_export_materializes_as_interface_callable() {
    let analysis = analyze(
        "@ publica\n@ nucleum\nfunctio gemma<magnitudo M, magnitudo K>(\n    tensor<f32, [M, K]> x\n) → tensor<f32, [M, K]> {\n    redde x\n}\n\nfunctio appellans(tensor<f32, [4, 8]> x) → tensor<f32, [4, 8]> {\n    redde gemma(x)\n}\n",
    );
    let interface =
        extract_file_interface_with_identity(&analysis, &["gemma".to_owned()], "test.fab", None)
            .expect("typed kernel twin export must be representable");

    let Some(FileExportKind::Function(callable)) =
        interface.exports.get("gemma").map(|export| &export.kind)
    else {
        panic!(
            "expected gemma function export, got {:?}",
            interface.exports
        );
    };
    let param_names: Vec<&str> = callable
        .type_params
        .iter()
        .map(|param| param.name.as_str())
        .collect();
    assert_eq!(param_names, vec!["M", "K"]);
    let expected = InterfaceTypeSnapshot::Tensor(
        Box::new(InterfaceTypeSnapshot::SizedNumeric(
            Primitive::Float,
            radix_module::semantic::NumericWidth::F32,
        )),
        radix_module::file_interface::InterfaceIndexSnapshot::Tuple(vec![
            radix_module::file_interface::InterfaceIndexSnapshot::Param("M".to_owned()),
            radix_module::file_interface::InterfaceIndexSnapshot::Param("K".to_owned()),
        ]),
    );
    assert_eq!(callable.params[0].ty, expected);
    assert_eq!(*callable.ret, expected);
    // KPC-WIRE library-cache parity: the twin keeps its v2 device contract
    // through the package export extraction path — public Kernel with a
    // source body channel.
    let device = callable
        .device
        .as_ref()
        .expect("typed kernel twin must retain its InterfaceDeviceContract");
    assert_eq!(device.role, InterfaceDeviceRole::Kernel);
    assert_eq!(device.visibility, InterfaceDeviceVisibility::Public);
    assert_eq!(device.body, InterfaceBodyChannel::Source);
}

const NONDUM_PRODUCER: &str = r#"@ publica
@ nondum "pending host dispatch"
functio later(textus s) → textus

@ publica
@ nondum ts
functio later_ts(textus s) → textus {
    redde s
}

@ publica
functio nunc(textus s) → textus {
    redde s
}
"#;

fn nondum_producer_interface() -> radix_module::file_interface::FileInterface {
    let analysis = analyze(NONDUM_PRODUCER);
    let export_names = ["later".to_owned(), "later_ts".to_owned(), "nunc".to_owned()];
    extract_file_interface_with_identity(&analysis, &export_names, "model.fab", None)
        .expect("extract interface")
}

#[test]
fn extract_file_interface_carries_nondum_gates() {
    let interface = nondum_producer_interface();

    for name in ["later", "later_ts", "nunc"] {
        assert!(
            matches!(
                interface.exports.get(name).map(|export| &export.kind),
                Some(FileExportKind::Function(_))
            ),
            "{name} stays exported so importers can resolve and refuse it"
        );
    }
    assert_eq!(
        interface.unavailable.get("later"),
        Some(&vec![radix_module::file_interface::InterfaceUnavailable {
            target: None,
            reason: Some("pending host dispatch".to_owned()),
        }])
    );
    assert_eq!(
        interface.unavailable.get("later_ts"),
        Some(&vec![radix_module::file_interface::InterfaceUnavailable {
            target: Some("ts".to_owned()),
            reason: None,
        }])
    );
    assert!(!interface.unavailable.contains_key("nunc"));
}

fn analyze_nondum_consumer(source: &str) -> Result<(), Vec<radix_module::diagnostics::Diagnostic>> {
    analyze_source(
        &Session::new(
            Config::default()
                .with_latin_locale()
                .with_target(radix_module::codegen::Target::HirRust),
        ),
        "consumer.fab",
        source,
        AnalyzeRequest {
            cli_program: None,
            contract: ModuleImportContract {
                file_interfaces: BTreeMap::from([(
                    "model".to_owned(),
                    nondum_producer_interface(),
                )]),
                ..ModuleImportContract::default()
            },
        },
    )
    .map(|_| ())
}

fn refused_functions(diagnostics: &[radix_module::diagnostics::Diagnostic]) -> Vec<String> {
    diagnostics
        .iter()
        .filter(|diagnostic| {
            matches!(
                diagnostic.diagnostic_id,
                Some(
                    DiagnosticId::ImportTargetBound
                        | DiagnosticId::NondumFunctionForTarget
                        | DiagnosticId::NondumMethodForTarget
                )
            )
        })
        .filter_map(|diagnostic| {
            diagnostic
                .args
                .iter()
                .find(|arg| arg.name == "function")
                .map(|arg| arg.value.clone())
        })
        .collect()
}

#[test]
fn imported_nondum_function_is_refused_through_the_extracted_interface() {
    let diagnostics = analyze_nondum_consumer(
        "importa ex \"model:types\" model\nincipit { nota model.later(\"x\") }\n",
    )
    .expect_err("a call to an imported nondum function must not compile");
    assert_eq!(
        refused_functions(&diagnostics),
        vec!["model.later".to_owned()]
    );
}

#[test]
fn imported_nondum_function_value_use_is_refused_through_the_extracted_interface() {
    let diagnostics = analyze_nondum_consumer(
        "importa ex \"model:types\" model\nincipit {\n    sit _ f ← model.later\n    tacet\n}\n",
    )
    .expect_err("a value use of an imported nondum function must not compile");
    assert_eq!(
        refused_functions(&diagnostics),
        vec!["model.later".to_owned()]
    );
}

#[test]
fn imported_nondum_function_is_usable_where_its_gate_does_not_apply() {
    // The `ts` gate on `later_ts` does not cover the Rust target.
    analyze_nondum_consumer(
        "importa ex \"model:types\" model\nincipit {\n    nota model.nunc(\"x\")\n    nota model.later_ts(\"y\")\n}\n",
    )
    .expect("ungated and other-target-gated functions compile");
}

const NONDUM_GENUS_PRODUCER: &str = r#"@ publica
genus Nexus {
    varia signatus id

    @ nondum "pending host dispatch"
    functio claude() → vacuum

    @ nondum ts
    functio mitte() → vacuum {
        tacet
    }

    functio lege() → signatus {
        redde ego.id
    }
}
"#;

fn nondum_type_interface() -> radix_module::file_interface::FileInterface {
    let analysis = analyze(NONDUM_GENUS_PRODUCER);
    extract_file_interface_with_identity(&analysis, &["Nexus".to_owned()], "model.fab", None)
        .expect("extract interface")
}

#[test]
fn extract_file_interface_carries_nondum_method_gates() {
    let interface = nondum_type_interface();
    let Some(FileExportKind::Struct(strukt)) =
        interface.exports.get("Nexus").map(|export| &export.kind)
    else {
        panic!("Nexus exports as a struct");
    };
    let gates = |name: &str| {
        strukt
            .methods
            .iter()
            .find(|method| method.name == name)
            .unwrap_or_else(|| panic!("method {name} stays exported"))
            .unavailable
            .clone()
    };
    assert_eq!(
        gates("claude"),
        vec![radix_module::file_interface::InterfaceUnavailable {
            target: None,
            reason: Some("pending host dispatch".to_owned()),
        }]
    );
    assert_eq!(
        gates("mitte"),
        vec![radix_module::file_interface::InterfaceUnavailable {
            target: Some("ts".to_owned()),
            reason: None,
        }]
    );
    assert_eq!(
        gates("lege"),
        [] as [radix_module::file_interface::InterfaceUnavailable; 0]
    );
}

#[test]
fn imported_nondum_method_is_refused_through_the_extracted_interface() {
    let analyze_consumer = |body: &str| {
        analyze_source(
            &Session::new(Config::default().with_latin_locale().with_target(radix_module::codegen::Target::HirRust)),
            "consumer.fab",
            &format!(
                "importa ex \"model:types\" model\nincipit {{\n    varia model.Nexus n ← model.Nexus {{ id = 1 }}\n{body}\n}}\n"
            ),
            AnalyzeRequest {
                cli_program: None,
                contract: ModuleImportContract {
                    file_interfaces: BTreeMap::from([(
                        "model".to_owned(),
                        nondum_type_interface(),
                    )]),
                    ..ModuleImportContract::default()
                },
            },
        )
        .map(|_| ())
    };
    let diagnostics = analyze_consumer("    n.claude()")
        .expect_err("a call to an imported nondum method must not compile");
    assert_eq!(
        refused_functions(&diagnostics),
        vec!["Nexus.claude".to_owned()]
    );

    // The ts gate on `mitte` does not cover Rust, and `lege` is ungated.
    analyze_consumer("    n.mitte()\n    nota n.lege()")
        .expect("ungated and other-target-gated methods compile");
}

const SIZED_PRODUCER: &str = r"@ publica
genus Block {
    varia signatus scale
    varia lista<signatus, magnitudo 4> qs
}

@ publica
typus Quad = lista<signatus, magnitudo 4>

@ publica
typus Window = lista<signatus, magnitudo 2…5>
";

fn sized_producer_interface() -> radix_module::file_interface::FileInterface {
    let producer = analyze(SIZED_PRODUCER);
    extract_file_interface_with_identity(
        &producer,
        &["Block".to_owned(), "Quad".to_owned(), "Window".to_owned()],
        "sized.fab",
        None,
    )
    .expect("a public export carrying a sized or ranged list extracts (prior work)")
}

fn analyze_sized_consumer(source: &str) -> Result<(), Vec<radix_module::diagnostics::Diagnostic>> {
    analyze_source(
        &Session::new(
            Config::default()
                .with_latin_locale()
                .with_target(radix_module::codegen::Target::HirRust),
        ),
        "consumer.fab",
        source,
        AnalyzeRequest {
            cli_program: None,
            contract: ModuleImportContract {
                file_interfaces: BTreeMap::from([("sized".to_owned(), sized_producer_interface())]),
                ..ModuleImportContract::default()
            },
        },
    )
    .map(|_| ())
}

#[test]
fn sized_and_ranged_list_exports_snapshot_with_their_size_facts() {
    let interface = sized_producer_interface();

    let Some(FileExportKind::Struct(block)) =
        interface.exports.get("Block").map(|export| &export.kind)
    else {
        panic!("Block export missing: {interface:?}");
    };
    let qs = block
        .fields
        .iter()
        .find(|field| field.name == "qs")
        .expect("qs field");
    assert!(matches!(
        &qs.ty,
        InterfaceTypeSnapshot::BoundedArray(_, InterfaceIndexSnapshot::Literal(4))
    ));

    let Some(FileExportKind::TypeAlias(quad)) =
        interface.exports.get("Quad").map(|export| &export.kind)
    else {
        panic!("Quad alias export missing");
    };
    assert!(matches!(
        &quad.body,
        InterfaceTypeSnapshot::BoundedArray(_, InterfaceIndexSnapshot::Literal(4))
    ));

    let Some(FileExportKind::TypeAlias(window)) =
        interface.exports.get("Window").map(|export| &export.kind)
    else {
        panic!("Window alias export missing");
    };
    assert!(matches!(
        &window.body,
        InterfaceTypeSnapshot::RangedArray {
            min: 2,
            max: Some(5),
            ..
        }
    ));
}

#[test]
fn imported_sized_aliases_allow_indexed_reads() {
    analyze_sized_consumer(
        r#"importa ex "sized:types" sized

functio quad(sized.Quad q) → signatus { redde q[2] }
functio fenestra(sized.Window w) → signatus { redde w[0] }
functio extrema() → signatus {
    varia sized.Window lo ← [1, 2]
    varia sized.Window hi ← [1, 2, 3, 4, 5]
    redde lo[0] + hi[4]
}
"#,
    )
    .expect("imported sized aliases support indexed reads");

    for values in ["[1]", "[1, 2, 3, 4, 5, 6]"] {
        let source = format!(
            "importa ex \"sized:types\" sized\nfunctio vacua() → signatus {{\n    varia sized.Window w ← {values}\n    redde w[0]\n}}\n"
        );
        let diagnostics = analyze_sized_consumer(&source)
            .expect_err("a list outside the imported range must be rejected");
        assert!(
            diagnostics.iter().any(|d| d.diagnostic_id
                == Some(radix_module::diagnostics::DiagnosticId::RangedListLengthOutOfRange)),
            "{diagnostics:?}"
        );
    }
}

#[test]
fn imported_sized_alias_returns_preserve_named_place_refusal() {
    let diagnostics = analyze_sized_consumer(
        r#"importa ex "sized:types" sized

functio quad(sized.Quad q) → lista<signatus, magnitudo 4> { redde q }
functio fenestra(sized.Window w) → lista<signatus, magnitudo 2…5> { redde w }
"#,
    )
    .expect_err("returning imported bounded parameters by name is refused");
    let names: Vec<_> = diagnostics
        .iter()
        .filter(|d| {
            d.diagnostic_id
                == Some(radix_module::diagnostics::DiagnosticId::BoundedBufferNamedPlace)
        })
        .flat_map(|d| {
            d.args
                .iter()
                .filter(|arg| arg.name == "name")
                .map(|arg| arg.value.as_str())
        })
        .collect();
    assert_eq!(names, ["q", "w"], "{diagnostics:?}");

    analyze_sized_consumer(
        r#"importa ex "sized:types" sized

functio quad(sized.Quad q) → lista<signatus, magnitudo 4> {
    sit sized.Quad owned ← exemplum q
    redde owned
}
functio fenestra(sized.Window w) → lista<signatus, magnitudo 2…5> {
    sit sized.Window owned ← exemplum w
    redde owned
}
"#,
    )
    .expect("copied imported bounded parameters can be returned as local values");
}

#[test]
fn imported_sized_list_field_and_aliases_keep_their_size_rules() {
    analyze_sized_consumer(
        r#"importa ex "sized:types" sized

functio lege(sized.Block b) → signatus {
    redde b.qs[2] + b.scale
}

functio quad(sized.Quad q) → lista<signatus, magnitudo 4> {
    sit sized.Quad owned ← exemplum q
    redde owned
}

functio fenestra(sized.Window w) → lista<signatus, magnitudo 2…5> {
    sit sized.Window owned ← exemplum w
    redde owned
}
"#,
    )
    .expect("imported sized and ranged lists keep their identity");

    // The size rules still bind on the importing side: a four-slot field is
    // not an eight-slot list, and a range never holds fewer than its minimum.
    let diagnostics = analyze_sized_consumer(
        r#"importa ex "sized:types" sized

functio lege(sized.Block b) → lista<signatus, magnitudo 8> {
    sit lista<signatus, magnitudo 4> qs ← exemplum b.qs
    redde qs
}
"#,
    )
    .expect_err("a four-slot list field must not satisfy an eight-slot list");
    assert!(
        diagnostics.iter().any(|d| d.diagnostic_id
            == Some(radix_module::diagnostics::DiagnosticId::IncompatibleTensorIndex)),
        "{diagnostics:?}"
    );

    let diagnostics = analyze_sized_consumer(
        r#"importa ex "sized:types" sized

functio vacua() → signatus {
    varia sized.Window w ← [1]
    redde w[0]
}
"#,
    )
    .expect_err("a one-element list never fits a range with minimum two");
    assert!(
        diagnostics.iter().any(|d| d.diagnostic_id
            == Some(radix_module::diagnostics::DiagnosticId::RangedListLengthOutOfRange)),
        "{diagnostics:?}"
    );
}

#[test]
fn ordinary_source_exports_carry_only_closed_scalar_f32_proofs() {
    let analysis = analyze(
        r"
functio leaf(f32 x) → f32 { redde x * x }
functio chain(f32 x) → f32 { redde leaf(x) }
functio generic<T>(T x) → T { redde x }
functio text(textus x) → textus { redde x }
",
    );
    let names = ["leaf", "chain", "generic", "text"].map(str::to_owned);
    let interface = extract_file_interface_with_identity(&analysis, &names, "proof.fab", None)
        .expect("snapshot source proofs");
    for name in ["leaf", "chain"] {
        let FileExportKind::Function(callable) = &interface.exports[name].kind else {
            panic!("function")
        };
        assert_eq!(
            callable.eligibility,
            Some(InterfaceEligibilityContract {
                proof: InterfaceEligibilityProof::ScalarF32V1,
                body: InterfaceBodyChannel::Source,
            })
        );
        assert!(callable.device.is_none());
    }
    for name in ["generic", "text"] {
        let FileExportKind::Function(callable) = &interface.exports[name].kind else {
            panic!("function")
        };
        assert!(callable.eligibility.is_none());
    }
    // The import binding is consumer-owned and does not change proof identity.
    for alias in ["math", "renamed"] {
        let mut resolver = radix_module::semantic::Resolver::new();
        let mut interner = radix_module::lexer::Interner::new();
        let mut types = radix_module::semantic::TypeTable::new();
        resolver
            .set_file_interfaces_from_snapshots(
                &BTreeMap::from([(alias.to_owned(), interface.clone())]),
                &mut interner,
                &mut types,
            )
            .expect("install under alias");
        let namespace = interner.intern(alias);
        let leaf = interner.intern("leaf");
        assert!(
            resolver
                .namespace_file_eligibility_contract_canonical(namespace, leaf)
                .is_some()
        );
        assert!(
            resolver
                .namespace_file_device_contract_canonical(namespace, leaf)
                .is_none()
        );
    }
}

#[test]
fn pure_static_source_exports_carry_closed_proofs_on_both_paths() {
    let analysis = analyze(
        r"
functio bits(i32 x, i32 y) purus generis → i32 { redde x ⊻ y }
functio lane(vf32[4] v) purus generis → f32 { redde v[0] }
functio unmarked(i32 x) → i32 { redde x ∧ 1 }
functio pure_only(i32 x) purus → i32 { redde x ∧ 1 }
functio chain(i32 x) purus generis → i32 { redde unmarked(x) }
",
    );
    let names = ["bits", "lane", "unmarked", "pure_only", "chain"].map(str::to_owned);
    let interface = extract_file_interface_with_identity(&analysis, &names, "proof.fab", None)
        .expect("interface");
    let contracts = extract_callable_contracts(&analysis, &names, "proof.fab").expect("contracts");
    for (index, name) in names.iter().enumerate() {
        let FileExportKind::Function(callable) = &interface.exports[name].kind else {
            panic!("function")
        };
        let proof = callable.eligibility.as_ref().map(|e| e.proof);
        assert_eq!(
            proof,
            if index < 2 {
                Some(InterfaceEligibilityProof::PureStaticV1)
            } else {
                None
            },
            "{name}"
        );
        assert_eq!(
            contracts
                .iter()
                .find(|c| &c.name == name)
                .expect("contract")
                .callable
                .eligibility,
            callable.eligibility,
            "{name}"
        );
    }
    // The consumer-owned namespace and alias must preserve only the producer's proof rows.
    for alias in ["math", "renamed"] {
        let mut resolver = radix_module::semantic::Resolver::new();
        let mut interner = radix_module::lexer::Interner::new();
        let mut types = radix_module::semantic::TypeTable::new();
        resolver
            .set_file_interfaces_from_snapshots(
                &BTreeMap::from([(alias.to_owned(), interface.clone())]),
                &mut interner,
                &mut types,
            )
            .expect("install interface");
        let namespace = interner.intern(alias);
        for (index, name) in names.iter().enumerate() {
            let member = interner.intern(name);
            let proof = resolver.namespace_file_eligibility_contract_canonical(namespace, member);
            assert_eq!(
                proof.map(|p| p.proof),
                if index < 2 {
                    Some(InterfaceEligibilityProof::PureStaticV1)
                } else {
                    None
                },
                "{alias}.{name}"
            );
        }
    }
}

#[test]
fn signature_only_export_never_claims_ordinary_body_proof() {
    let analysis = analyze_with(
        Config::default()
            .with_latin_locale()
            .with_bodyless_functions(),
        "functio external(f32 x) → f32",
    );
    let contracts =
        extract_callable_contracts(&analysis, &["external".to_owned()], "signature.fab")
            .expect("snapshot signature");
    assert!(contracts[0].callable.eligibility.is_none());
}

#[test]
fn imported_receiver_writes_are_preserved_for_pure_closures() {
    let producer = analyze(
        r"@ publica
genus Capsa {
    varia signatus valor
    functio grow() purus → vacuum { ego.valor ↑ }
    functio grow_twice() purus → vacuum { ego.grow() }
    functio grow_alias() purus → vacuum { varia Capsa alias ← ego alias.valor ↑ }
    functio via_alias() purus → vacuum { ego.grow_alias() }
    functio read() purus → signatus { redde ego.valor }
    functio noop() purus → vacuum { }
    functio read_local() purus → signatus { varia signatus n ← ego.valor redde n }
}",
    );
    let interface =
        extract_file_interface_with_identity(&producer, &["Capsa".to_owned()], "model.fab", None)
            .expect("extract interface");
    let Some(FileExportKind::Struct(strukt)) = interface.exports.get("Capsa").map(|e| &e.kind)
    else {
        panic!("missing class export");
    };
    assert_eq!(
        strukt
            .methods
            .iter()
            .find(|m| m.name == "grow")
            .unwrap()
            .callable
            .mutates_receiver,
        Some(true)
    );
    assert_eq!(
        strukt
            .methods
            .iter()
            .find(|m| m.name == "read")
            .unwrap()
            .callable
            .mutates_receiver,
        Some(false)
    );
    assert_eq!(
        strukt
            .methods
            .iter()
            .find(|m| m.name == "noop")
            .unwrap()
            .callable
            .mutates_receiver,
        Some(false)
    );
    for name in ["grow_alias", "via_alias"] {
        assert_eq!(
            strukt
                .methods
                .iter()
                .find(|m| m.name == name)
                .unwrap()
                .callable
                .mutates_receiver,
            Some(true),
            "{name}"
        );
    }
    for name in ["read_local"] {
        assert_eq!(
            strukt
                .methods
                .iter()
                .find(|m| m.name == name)
                .unwrap()
                .callable
                .mutates_receiver,
            None,
            "{name}"
        );
    }
    let local = analyze_source(
        &Session::new(
            Config::default()
                .with_latin_locale()
                .with_target(radix_module::codegen::Target::HirRust),
        ),
        "consumer.fab",
        r#"importa ex "model:types" model
incipit {
    sit () captura purus → signatus f ← functio () captura purus → signatus {
        varia model.Capsa box ← model.Capsa { valor = 1 }
        box.grow_alias()
        redde box.valor
    }
}"#,
        AnalyzeRequest {
            cli_program: None,
            contract: ModuleImportContract {
                file_interfaces: BTreeMap::from([("model".to_owned(), interface.clone())]),
                ..ModuleImportContract::default()
            },
        },
    );
    assert!(local.is_ok(), "closure-owned receiver: {:?}", local.err());
    for (method, accepted) in [
        ("grow", false),
        ("grow_twice", false),
        ("grow_alias", false),
        ("via_alias", false),
        ("read_local", false),
        ("read", true),
        ("noop", true),
    ] {
        let source = format!(
            r#"importa ex "model:types" model
incipit {{
    varia model.Capsa box ← model.Capsa {{ valor = 1 }}
    sit () captura purus → signatus f ← functio () captura purus → signatus {{
        box.{method}()
        redde box.valor
    }}
}}"#
        );
        let result = analyze_source(
            &Session::new(
                Config::default()
                    .with_latin_locale()
                    .with_target(radix_module::codegen::Target::HirRust),
            ),
            "consumer.fab",
            &source,
            AnalyzeRequest {
                cli_program: None,
                contract: ModuleImportContract {
                    file_interfaces: BTreeMap::from([("model".to_owned(), interface.clone())]),
                    ..ModuleImportContract::default()
                },
            },
        );
        if accepted {
            assert!(result.is_ok(), "{method}: {:?}", result.err());
        } else {
            let errors = result
                .err()
                .expect("mutating captured receiver must be rejected");
            assert!(
                errors.iter().any(|d| {
                    d.diagnostic_id == Some(DiagnosticId::PureCaptureMutationForbidden)
                }),
                "{method}: {errors:?}"
            );
        }
    }
}

#[test]
fn imported_receiver_writes_seed_provider_wrappers_across_three_modules() {
    // Producer B: an imported class whose `grow` mutates its receiver.
    let producer = analyze(
        r"@ publica
genus Capsa {
    varia signatus valor
    functio grow() purus → vacuum { ego.valor ↑ }
}",
    );
    let producer_interface =
        extract_file_interface_with_identity(&producer, &["Capsa".to_owned()], "model.fab", None)
            .expect("extract producer interface");

    // Provider A: wraps the imported mutator on a receiver field, and calls its own wrapper.
    let provider = analyze_source(
        &Session::new(
            Config::default()
                .with_latin_locale()
                .with_target(radix_module::codegen::Target::HirRust),
        ),
        "wrap.fab",
        r#"importa ex "model:types" model
@ publica
genus Custos {
    varia model.Capsa inner
    functio poke() purus → vacuum { ego.inner.grow() }
    functio poke_twice() purus → vacuum { ego.poke() }
    functio bump_param(model.Capsa other) purus → vacuum { other.grow() }
    functio via_alias() purus → vacuum { varia model.Capsa alias ← ego.inner alias.grow() }
    functio noop() purus → vacuum { }
}"#,
        AnalyzeRequest {
            cli_program: None,
            contract: ModuleImportContract {
                file_interfaces: BTreeMap::from([("model".to_owned(), producer_interface.clone())]),
                ..ModuleImportContract::default()
            },
        },
    )
    .expect("provider analysis must succeed");
    let local_wrapper = r#"importa ex "model:types" model
 genus Custos {
    varia model.Capsa inner
    functio poke() purus → vacuum { ego.inner.grow() }
    functio poke_twice() purus → vacuum { ego.poke() }
 }
 functio outer(Custos box) → signatus {
    sit () captura purus → signatus f ← functio () captura purus → signatus { box.poke_twice() redde 1 }
    redde f()
 }"#;
    let local_result = analyze_source(
        &Session::new(
            Config::default()
                .with_latin_locale()
                .with_target(radix_module::codegen::Target::HirRust),
        ),
        "local.fab",
        local_wrapper,
        AnalyzeRequest {
            cli_program: None,
            contract: ModuleImportContract {
                file_interfaces: BTreeMap::from([("model".to_owned(), producer_interface.clone())]),
                ..ModuleImportContract::default()
            },
        },
    );
    assert!(
        local_result
            .err()
            .expect("captured wrapper must be rejected")
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::PureCaptureMutationForbidden))
    );
    let provider_interface =
        extract_file_interface_with_identity(&provider, &["Custos".to_owned()], "wrap.fab", None)
            .expect("extract provider interface");
    let Some(FileExportKind::Struct(strukt)) =
        provider_interface.exports.get("Custos").map(|e| &e.kind)
    else {
        panic!("missing provider class export");
    };
    for (method, expected) in [
        ("poke", Some(true)),
        ("poke_twice", Some(true)),
        ("bump_param", None),
        ("via_alias", Some(true)),
        ("noop", Some(false)),
    ] {
        assert_eq!(
            strukt
                .methods
                .iter()
                .find(|m| m.name == method)
                .unwrap()
                .callable
                .mutates_receiver,
            expected,
            "{method}"
        );
    }

    // Consumer C: a pure closure on captured storage must be refused for both
    // wrappers and allowed for the proved non-mutating method.
    for (method, accepted) in [("poke", false), ("poke_twice", false), ("noop", true)] {
        let source = format!(
            r#"importa ex "wrap:types" wrap
functio outer(wrap.Custos box) → signatus {{
    sit () captura purus → signatus f ← functio () captura purus → signatus {{
        box.{method}()
        redde 1
    }}
    redde f()
}}"#
        );
        let result = analyze_source(
            &Session::new(
                Config::default()
                    .with_latin_locale()
                    .with_target(radix_module::codegen::Target::HirRust),
            ),
            "consumer.fab",
            &source,
            AnalyzeRequest {
                cli_program: None,
                contract: ModuleImportContract {
                    file_interfaces: BTreeMap::from([
                        ("model".to_owned(), producer_interface.clone()),
                        ("wrap".to_owned(), provider_interface.clone()),
                    ]),
                    ..ModuleImportContract::default()
                },
            },
        );
        if accepted {
            assert!(result.is_ok(), "{method}: {:?}", result.err());
        } else {
            let errors = result
                .err()
                .expect("mutating captured receiver must be rejected");
            assert!(
                errors.iter().any(|d| {
                    d.diagnostic_id == Some(DiagnosticId::PureCaptureMutationForbidden)
                }),
                "{method}: {errors:?}"
            );
        }
    }
}

#[test]
fn forwarded_word_policy_params_through_file_interface() {
    use radix_module::hir::WordPolicySlot;
    let producer = analyze_with(
        Config::default()
            .with_latin_locale()
            .with_target(radix_module::codegen::Target::HirRust)
            .with_cross_module_numeric_specialize_policy(
                radix_module::driver::CrossModuleNumericSpecializePolicy::DeferToPackage,
            ),
        r"
functio rotate<magnitudo D, via Layout ∈ [interleaved, half]>(tensor<f32, [D]> x, tensor<f32, [1, D, 3]> table) → tensor<f32, [D]> {
    redde x.rope<magnitudo D, via Layout>(0, table)
}
functio mask<via Mask ∈ [full, causal]>(tensor<f32, [4, 4]> x) → tensor<f32, [4, 4]> {
    redde x.softmax<via Mask>()
}
functio concrete(tensor<f32, [4, 4]> x) → tensor<f32, [4, 4]> {
    redde x.softmax<via causal>()
}
functio hidden<via Mask ∈ [full, causal]>(tensor<f32, [4, 4]> x) → tensor<f32, [4, 4]> {
    redde x.softmax<via Mask>()
}",
    );
    let exports = ["rotate", "mask", "concrete"].map(str::to_owned);
    let interface =
        extract_file_interface_with_identity(&producer, &exports, "ops.fab", None).unwrap();
    assert_eq!(interface.word_policy_params.len(), 2);
    assert_eq!(
        interface.word_policy_params["rotate"],
        vec![(1, "Layout".to_owned(), WordPolicySlot::RopeLayout)]
    );
    assert_eq!(
        interface.word_policy_params["mask"],
        vec![(0, "Mask".to_owned(), WordPolicySlot::SoftmaxMask)]
    );
    let consumer = analyze_source(
        &Session::new(
            Config::default()
                .with_latin_locale()
                .with_target(radix_module::codegen::Target::HirRust),
        ),
        "consumer.fab",
        "importa ex \"ops:types\" ops\n",
        AnalyzeRequest {
            cli_program: None,
            contract: ModuleImportContract {
                file_interfaces: BTreeMap::from([("ops".to_owned(), interface)]),
                ..ModuleImportContract::default()
            },
        },
    )
    .expect("import succeeds");
    let mut interner = consumer.interner.clone();
    let ns = interner.intern("ops");
    let name = interner.intern("rotate");
    let layout = interner.intern("Layout");
    assert_eq!(
        consumer
            .resolver
            .namespace_file_function_word_policy_params(ns, name),
        Some(&[(1, layout, WordPolicySlot::RopeLayout)][..])
    );
}

#[test]
fn transitive_and_imported_word_policy_params_through_file_interface() {
    use radix_module::hir::WordPolicySlot;
    let config = || {
        Config::default()
            .with_latin_locale()
            .with_target(radix_module::codegen::Target::HirRust)
            .with_cross_module_numeric_specialize_policy(
                radix_module::driver::CrossModuleNumericSpecializePolicy::DeferToPackage,
            )
    };
    let producer = analyze_with(
        config(),
        r"
functio mask<via Mask ∈ [full, causal]>(tensor<f32, [4, 4]> x) → tensor<f32, [4, 4]> {
    redde x.softmax<via Mask>()
}
functio wrapped<via Choice ∈ [full, causal]>(tensor<f32, [4, 4]> x) → tensor<f32, [4, 4]> {
    redde mask<via Choice>(x)
}",
    );
    let producer_exports = ["mask", "wrapped"].map(str::to_owned);
    let producer_interface =
        extract_file_interface_with_identity(&producer, &producer_exports, "ops.fab", None)
            .unwrap();
    assert_eq!(
        producer_interface.word_policy_params["wrapped"],
        vec![(0, "Choice".to_owned(), WordPolicySlot::SoftmaxMask)]
    );

    let middleware = analyze_source(
        &Session::new(config()),
        "mid.fab",
        r#"
importa ex "ops:types" ops
functio relay<via Pick ∈ [full, causal]>(tensor<f32, [4, 4]> x) → tensor<f32, [4, 4]> {
    redde ops.wrapped<via Pick>(x)
}
"#,
        AnalyzeRequest {
            cli_program: None,
            contract: ModuleImportContract {
                file_interfaces: BTreeMap::from([("ops".to_owned(), producer_interface)]),
                ..ModuleImportContract::default()
            },
        },
    )
    .expect("middleware analyzes");
    let middleware_exports = ["relay".to_owned()];
    let middleware_interface =
        extract_file_interface_with_identity(&middleware, &middleware_exports, "mid.fab", None)
            .unwrap();
    assert_eq!(
        middleware_interface.word_policy_params["relay"],
        vec![(0, "Pick".to_owned(), WordPolicySlot::SoftmaxMask)]
    );
}

#[test]
fn extract_file_interface_shader_contract_roles() {
    let analysis = analyze(
        r#"
@ publica
@ shader_contract "vertex_layout"
functio layout() → bivalens { redde verum }
@ publica
functio plain() → bivalens { redde verum }
@ shader_contract "bound_resource_binding"
functio hidden() → bivalens { redde verum }
"#,
    );
    let interface = extract_file_interface_with_identity(
        &analysis,
        &["layout".into(), "plain".into()],
        "test.fab",
        None,
    )
    .unwrap();
    assert_eq!(interface.shader_contract_roles.len(), 1);
    assert_eq!(
        interface
            .shader_contract_roles
            .get("layout")
            .map(String::as_str),
        Some("vertex_layout")
    );
}

#[test]
fn pure_static_exports_refuse_recursive_dependencies() {
    let analysis = analyze(
        r"
functio looped(i32 x) purus generis → i32 { redde looped(x) }
functio caller(i32 x) purus generis → i32 { redde looped(x) }
functio left(i32 x) purus generis → i32 { redde right(x) }
functio right(i32 x) purus generis → i32 { redde left(x) }
functio leaf(i32 x) purus generis → i32 { redde x ⊻ x }
functio safe_chain(i32 x) purus generis → i32 { redde leaf(x) }
",
    );
    let names = ["looped", "caller", "left", "right", "leaf", "safe_chain"].map(str::to_owned);
    let interface = extract_file_interface_with_identity(&analysis, &names, "proof.fab", None)
        .expect("interface");
    let contracts = extract_callable_contracts(&analysis, &names, "proof.fab").expect("contracts");
    for (name, expected) in [
        ("looped", false),
        ("caller", false),
        ("left", false),
        ("right", false),
        ("leaf", true),
        ("safe_chain", true),
    ] {
        let FileExportKind::Function(callable) = &interface.exports[name].kind else {
            panic!("function")
        };
        assert_eq!(callable.eligibility.is_some(), expected, "{name}");
        assert_eq!(
            contracts
                .iter()
                .find(|contract| contract.name == name)
                .expect("contract")
                .callable
                .eligibility,
            callable.eligibility,
            "{name}"
        );
    }
}

#[test]
fn assoc_size_hir_exports_preserve_requirements() {
    let analysis = analyze(
        "@ publica\nimplendum Forma { fixum magnitudo N }\n@ publica\nimplendum Vacuum { }",
    );
    let interface = extract_file_interface_with_identity(
        &analysis,
        &["Forma".to_owned(), "Vacuum".to_owned()],
        "test.fab",
        None,
    )
    .expect("extract interface");
    assert_eq!(
        interface.assoc_size_requirements.get("Forma"),
        Some(&vec!["N".to_owned()])
    );
    assert_eq!(
        interface.assoc_size_requirements.get("Vacuum"),
        Some(&vec![])
    );
}

#[test]
fn assoc_size_analyzed_supplier_round_trip_with_defaults() {
    use radix_module::file_interface::{
        InterfaceAssocSizeSupply as Supply, InterfaceAssocSizeSupplyRow as Row,
    };
    let analysis = analyze(
        "@ publica\ngenus Capsa<magnitudo D> { fixum magnitudo N = D varia signatus x = 7 }\n@ publica\ngenus Lapis { fixum magnitudo N = 4 }",
    );
    let interface = extract_file_interface_with_identity(
        &analysis,
        &["Capsa".into(), "Lapis".into()],
        "test.fab",
        None,
    )
    .expect("forwarded supply must export");
    let expected = [
        vec![Row {
            name: "N".into(),
            supply: Supply::ParamRef("D".into()),
        }],
        vec![Row {
            name: "N".into(),
            supply: Supply::Literal(4),
        }],
    ];
    for (name, rows) in ["Capsa", "Lapis"].into_iter().zip(&expected) {
        assert_eq!(interface.assoc_size_supplies.get(name), Some(rows));
    }
    let FileExportKind::Struct(capsa) = &interface.exports["Capsa"].kind else {
        panic!("struct")
    };
    assert!(
        capsa
            .fields
            .iter()
            .any(|field| field.name == "x" && field.default.is_some())
    );
    let consumer = analyze_source(
        &Session::new(
            Config::default()
                .with_latin_locale()
                .with_target(radix_module::codegen::Target::HirRust),
        ),
        "consumer.fab",
        "importa ex \"model:types\" model",
        AnalyzeRequest {
            cli_program: None,
            contract: ModuleImportContract {
                file_interfaces: BTreeMap::from([("model".to_owned(), interface.clone())]),
                ..ModuleImportContract::default()
            },
        },
    )
    .expect("consumer imports supplier");
    let mut consumer_interner = consumer.interner.clone();
    let namespace = consumer_interner.intern("model");
    for (name, rows) in ["Capsa", "Lapis"].into_iter().zip(&expected) {
        let member = consumer_interner.intern(name);
        let owner = consumer
            .resolver
            .namespace_file_struct_def(namespace, member)
            .expect("consumer owner");
        assert_eq!(
            consumer
                .resolver
                .snapshot_assoc_size_supplies(owner, &consumer_interner)
                .as_ref(),
            Some(rows)
        );
        if name == "Capsa" {
            let structs = consumer.resolver.imported_file_structs();
            let fields = &structs.iter().find(|entry| entry.0 == owner).unwrap().1;
            assert!(
                fields
                    .iter()
                    .any(|field| consumer_interner.resolve(field.name) == "x"
                        && field.init.is_some())
            );
        }
    }
    let mut resolver = radix_module::semantic::Resolver::new();
    let mut interner = radix_module::lexer::Interner::new();
    interner.intern("consumer-only");
    let mut types = radix_module::semantic::TypeTable::new();
    resolver
        .set_file_interfaces_from_snapshots(
            &BTreeMap::from([("lib".into(), interface.clone())]),
            &mut interner,
            &mut types,
        )
        .unwrap();
    let namespace = interner.intern("lib");
    for (name, rows) in ["Capsa", "Lapis"].into_iter().zip(expected) {
        let member = interner.intern(name);
        let owner = resolver
            .namespace_file_struct_def(namespace, member)
            .expect("imported owner");
        assert_eq!(
            resolver.snapshot_assoc_size_supplies(owner, &interner),
            Some(rows)
        );
    }
}
