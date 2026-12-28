//! Imported-call parameter modes must count a forwarded `mut` tensor as use.
//!
//! Cover file namespaces, package namespaces, and selective member imports for
//! both imported kernels and ordinary functions. A non-`mut` contract remains
//! a read and must retain WARN008.

use crate::file_interface::{
    FileExport, FileExportKind, FileInterface, InterfaceBodyChannel, InterfaceCallable,
    InterfaceDeviceContract, InterfaceDeviceRole, InterfaceDeviceVisibility,
    InterfaceIndexSnapshot, InterfaceNominalKind, InterfaceNominalType, InterfaceParam,
    InterfaceStructExport, InterfaceTypeSnapshot,
};
use crate::passes::visibility_annotation::VisibilityTier;
use crate::test_support::analyze_source_with_config;
use crate::{PassConfig, Primitive, SemanticMutability, SemanticParamMode, WarningKind};
use radix_target::Target;
use std::collections::BTreeMap;

fn tensor() -> InterfaceTypeSnapshot {
    InterfaceTypeSnapshot::Tensor(
        Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Float)),
        InterfaceIndexSnapshot::Tuple(vec![InterfaceIndexSnapshot::Literal(2)]),
    )
}

fn mut_tensor() -> InterfaceTypeSnapshot {
    InterfaceTypeSnapshot::Ref(SemanticMutability::Mutable, Box::new(tensor()))
}

fn param(ty: InterfaceTypeSnapshot, mode: SemanticParamMode) -> InterfaceParam {
    InterfaceParam {
        ty,
        mode,
        optional: false,
        sponte: false,
        axis: false,
        has_default: false,
    }
}

fn imported_calls_interface() -> FileInterface {
    let mut interface = FileInterface::new();
    for (name, mode, device) in [
        ("kernel_mut", SemanticParamMode::MutRef, true),
        ("function_mut", SemanticParamMode::MutRef, false),
        ("kernel_read", SemanticParamMode::Owned, true),
        ("function_read", SemanticParamMode::Owned, false),
    ] {
        interface.insert(FileExport {
            name: name.to_owned(),
            kind: FileExportKind::Function(InterfaceCallable {
                mutates_receiver: Some(false),
                type_params: Vec::new(),
                tensor_edge_policy_requirements: Vec::new(),
                params: vec![param(
                    if mode == SemanticParamMode::MutRef {
                        mut_tensor()
                    } else {
                        tensor()
                    },
                    mode,
                )],
                ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Void)),
                err: None,
                is_async: false,
                is_generator: false,
                eligibility: None,
                device: device.then_some(InterfaceDeviceContract {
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
    }
    interface
}

fn analyze_import_form(
    import: &str,
    body: &str,
    path: &str,
) -> crate::test_support::AnalyzedFixture {
    let names = ["kernel_mut", "function_mut", "kernel_read", "function_read"];
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    config.namespace_exports = BTreeMap::from([(
        "lib".to_owned(),
        names
            .into_iter()
            .map(|name| (name.to_owned(), VisibilityTier::Public))
            .collect(),
    )]);
    // The interface is installed under both import identities because the
    // resolver distinguishes the module path from the caller's local alias.
    config.file_interfaces = BTreeMap::from([
        ("lib".to_owned(), imported_calls_interface()),
        (path.to_owned(), imported_calls_interface()),
    ]);
    let source = format!("{import}\n\n{body}\n\nmain {{}}\n");
    analyze_source_with_config(&source, config)
}

fn warning_count(result: &crate::test_support::AnalyzedFixture) -> usize {
    result
        .diagnostics
        .iter()
        .filter(|diagnostic| {
            diagnostic.kind == crate::SemanticErrorKind::Warning(WarningKind::UnusedMutRefParam)
        })
        .count()
}

fn assert_no_errors(result: &crate::test_support::AnalyzedFixture) {
    let errors = result
        .diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.is_error())
        .collect::<Vec<_>>();
    assert!(errors.is_empty(), "unexpected errors: {errors:?}");
}

fn imported_imports(form: &str) -> (String, &'static str) {
    match form {
        "namespace" => ("import from \"./lib\" lib".to_owned(), "./lib"),
        "package" => ("import from \"vendor:lib\" lib".to_owned(), "vendor:lib"),
        "member" => (
            "import from \"./lib\" const kernel_mut, function_mut, kernel_read, function_read"
                .to_owned(),
            "./lib",
        ),
        _ => unreachable!(),
    }
}

fn call_name(form: &str, member: &str) -> String {
    match form {
        "namespace" | "package" => format!("lib.{member}"),
        "member" => member.to_owned(),
        _ => unreachable!(),
    }
}

#[test]
fn mut_tensor_forwarding_to_imported_kernel_and_function_suppresses_warn008_for_each_import_form() {
    for form in ["namespace", "package", "member"] {
        let (import, path) = imported_imports(form);
        for (callee, kernel) in [("kernel_mut", true), ("function_mut", false)] {
            let call = call_name(form, callee);
            let body = if kernel {
                format!(
                    "@ kernel\n@ public\nfn forward(mut tensor<f64, [2]> value) → void {{\n    {call}(mut value)\n}}"
                )
            } else {
                format!(
                    "fn forward(mut tensor<f64, [2]> value) → void {{\n    {call}(mut value)\n}}"
                )
            };
            let result = analyze_import_form(&import, &body, path);
            assert_no_errors(&result);
            assert_eq!(
                warning_count(&result),
                0,
                "{form} import forwarding to {callee} should satisfy WARN008: {:?}",
                result.diagnostics
            );
        }
    }
}

#[test]
fn mut_tensor_forwarded_only_to_imported_nonmut_parameter_still_warns_for_each_import_form() {
    for form in ["namespace", "package", "member"] {
        let (import, path) = imported_imports(form);
        let callee = call_name(form, "function_read");
        let body =
            format!("fn forward(mut tensor<f64, [2]> value) → void {{\n    {callee}(value)\n}}");
        let result = analyze_import_form(&import, &body, path);
        assert_no_errors(&result);
        assert_eq!(
            warning_count(&result),
            1,
            "{form} import to a non-mut parameter must retain WARN008: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn mut_class_forwarding_counts_as_use_but_read_only_does_not() {
    let source = r#"
class Buffer {
    mut signed value = 0
}
fn write(mut Buffer buf) → void {
    buf.value ← 1
}
fn read(Buffer buf) → signed {
    return buf.value
}
BODY
main {}
"#;
    for (body, expected) in [
        ("fn forward(mut Buffer buf) → void { write(mut buf) }", 0),
        (
            "fn read_only(mut Buffer buf) → signed { return read(buf) }",
            1,
        ),
    ] {
        let mut config = PassConfig::for_target(Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .expect("load English locale pack"),
        );
        let result = analyze_source_with_config(&source.replace("BODY", body), config);
        assert_no_errors(&result);
        assert_eq!(
            warning_count(&result),
            expected,
            "{body}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn mut_class_forwarding_through_file_namespace_counts_only_mut_callee() {
    let buffer_type = InterfaceTypeSnapshot::Nominal(InterfaceNominalType {
        kind: InterfaceNominalKind::Struct,
        name: "Buffer".to_owned(),
        identity: None,
        kind_guessed: false,
    });
    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "Buffer".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            name: "Buffer".to_owned(),
            params: Vec::new(),
            fields: Vec::new(),
            methods: Vec::new(),
            annotation_contract: None,
        }),
    });
    for (name, mode) in [
        ("write", SemanticParamMode::MutRef),
        ("read", SemanticParamMode::Owned),
    ] {
        let ty = if mode == SemanticParamMode::MutRef {
            InterfaceTypeSnapshot::Ref(SemanticMutability::Mutable, Box::new(buffer_type.clone()))
        } else {
            buffer_type.clone()
        };
        interface.insert(FileExport {
            name: name.to_owned(),
            kind: FileExportKind::Function(InterfaceCallable {
                mutates_receiver: Some(false),
                type_params: Vec::new(),
                tensor_edge_policy_requirements: Vec::new(),
                params: vec![param(ty, mode)],
                ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Void)),
                err: None,
                is_async: false,
                is_generator: false,
                eligibility: None,
                device: None,
                is_capturing: false,
                is_pure: false,
                is_readonly: false,
                is_static: false,
            }),
        });
    }
    for (call, expected) in [("buffer.write(mut buf)", 0), ("buffer.read(buf)", 1)] {
        let mut config = PassConfig::for_target(Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .expect("load English locale pack"),
        );
        config.namespace_exports = BTreeMap::from([(
            "buffer".to_owned(),
            ["Buffer", "write", "read"]
                .into_iter()
                .map(|name| (name.to_owned(), VisibilityTier::Public))
                .collect(),
        )]);
        config.file_interfaces = BTreeMap::from([
            ("buffer".to_owned(), interface.clone()),
            ("./buffer".to_owned(), interface.clone()),
        ]);
        let source = format!(
            "import from \"./buffer\" buffer\nfn forward(mut buffer.Buffer buf) → void {{ {call} }}\nmain {{}}\n"
        );
        let result = analyze_source_with_config(&source, config);
        assert_no_errors(&result);
        assert_eq!(
            warning_count(&result),
            expected,
            "{call}: {:?}",
            result.diagnostics
        );
    }
}
