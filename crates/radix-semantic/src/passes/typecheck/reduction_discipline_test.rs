use crate::PassConfig;
use crate::locale::LocalePack;
use crate::test_support::analyze_source_with_config;
use radix_diagnostics::DiagnosticId;
use radix_target::Target;

#[test]
fn fold_helpers_follow_settled_discipline() {
    for (case, expected) in [
        ("pure-static-fold-helpers", false),
        ("impure-fold-helper", true),
        ("non-static-fold-helper", true),
    ] {
        let path = format!(
            "{}/../../corpus/behavior/reduction/{case}/main.fab",
            env!("CARGO_MANIFEST_DIR")
        );
        let source = std::fs::read_to_string(path).unwrap();
        let source = source
            .split_once("+++ faber")
            .unwrap()
            .1
            .split("+++ text")
            .next()
            .unwrap()
            .lines()
            .filter(|line| !line.contains("import from") && !line.contains("console.out"))
            .collect::<Vec<_>>()
            .join("\n");
        let mut config = PassConfig::for_target(Target::HirRust);
        config.locale_pack = Some(
            LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap(),
        );
        let result = analyze_source_with_config(&source, config);
        let count = result
            .diagnostics
            .iter()
            .filter(|d| d.diagnostic_id == Some(DiagnosticId::ReductionBodyContext))
            .count();
        if expected {
            assert_eq!(count, 2, "{case}: {:?}", result.diagnostics);
        } else {
            assert!(result.success(), "{case}: {:?}", result.diagnostics);
        }
    }
}

#[test]
fn imported_fold_helpers_require_both_contract_flags() {
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceCallable, InterfaceParam,
        InterfaceTypeSnapshot,
    };
    use crate::passes::visibility_annotation::VisibilityTier;
    use radix_types::{NumericWidth, Primitive, SemanticParamMode};
    use std::collections::BTreeMap;

    for (pure, static_) in [(true, true), (true, false), (false, true)] {
        let f32_ty = InterfaceTypeSnapshot::SizedNumeric(Primitive::Float, NumericWidth::F32);
        let mut interface = FileInterface::new();
        interface.insert(FileExport {
            name: "step".into(),
            kind: FileExportKind::Function(InterfaceCallable {
                type_params: vec![],
                tensor_edge_policy_requirements: vec![],
                params: vec![InterfaceParam {
                    ty: f32_ty.clone(),
                    mode: SemanticParamMode::Owned,
                    optional: false,
                    sponte: false,
                    axis: false,
                    has_default: false,
                }],
                ret: Box::new(f32_ty),
                err: None,
                is_async: false,
                is_generator: false,
                is_capturing: false,
                is_pure: pure,
                is_readonly: false,
                is_static: static_,
                mutates_receiver: Some(false),
                eligibility: None,
                device: None,
            }),
        });
        let source = std::fs::read_to_string(format!(
            "{}/../../corpus/behavior/reduction/imported-pure-static-fold-helper/main.fab",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap();
        let source = source
            .split_once("+++ faber")
            .unwrap()
            .1
            .split("+++ text")
            .next()
            .unwrap()
            .lines()
            .filter(|line| !line.contains("norma:console") && !line.contains("console.out"))
            .collect::<Vec<_>>()
            .join("\n");
        let mut config = PassConfig::for_target(Target::HirRust);
        config.locale_pack = Some(
            LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap(),
        );
        config.file_interfaces = BTreeMap::from([("helper".into(), interface)]);
        config.namespace_exports = BTreeMap::from([(
            "helper".into(),
            BTreeMap::from([("step".into(), VisibilityTier::Public)]),
        )]);
        let result = analyze_source_with_config(&source, config);
        let count = result
            .diagnostics
            .iter()
            .filter(|d| d.diagnostic_id == Some(DiagnosticId::ReductionBodyContext))
            .count();
        if pure && static_ {
            assert!(result.success(), "{:?}", result.diagnostics);
        } else {
            assert_eq!(count, 2, "{:?}", result.diagnostics);
        }
    }
}
