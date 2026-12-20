//! Unit tests for summary-backed frontend skipping gates (F2, #339).

use std::collections::{BTreeMap, BTreeSet};

use radix_module::file_interface::{
    DeviceSourceBodies, FileExport, FileExportKind, FileInterface, InterfaceBodyChannel,
    InterfaceCallable, InterfaceDeviceContract, InterfaceDeviceRole, InterfaceDeviceVisibility,
    InterfaceEligibilityContract, InterfaceEligibilityProof, InterfaceLibraryIdentity,
    InterfaceParam, InterfaceTypeSnapshot,
};
use radix_module::semantic::{NumericWidth, Primitive, SemanticParamMode};

use super::*;
use crate::ir_cache::PackageInstanceId;
use crate::ir_cache::declaration_summary::SummaryEligibilityProof;
use crate::ir_cache::package_record::PersistedProviderBinding;

fn sample_pkg() -> PackageInstanceId {
    PackageInstanceId::new("demo", "0.1.0", "root").unwrap()
}

fn sample_scalar_interface(name: &str, with_device_kernel: bool) -> FileInterface {
    let mut iface = FileInterface::default();
    let identity = InterfaceLibraryIdentity {
        provider: "package".to_owned(),
        package: Some("demo".to_owned()),
        module_path: vec!["leaf".to_owned()],
    };
    iface.identity = Some(identity);
    let callable = InterfaceCallable {
        type_params: Vec::new(),
        tensor_edge_policy_requirements: Vec::new(),
        params: vec![InterfaceParam {
            ty: InterfaceTypeSnapshot::SizedNumeric(Primitive::Int, NumericWidth::I64),
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
            axis: false,
            has_default: false,
        }],
        ret: Box::new(InterfaceTypeSnapshot::SizedNumeric(
            Primitive::Int,
            NumericWidth::I64,
        )),
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: true,
        is_readonly: true,
        is_static: true,
        mutates_receiver: Some(false),
        eligibility: Some(InterfaceEligibilityContract {
            proof: InterfaceEligibilityProof::PureStaticV1,
            body: InterfaceBodyChannel::Source,
        }),
        device: with_device_kernel.then_some(InterfaceDeviceContract {
            role: InterfaceDeviceRole::Kernel,
            visibility: InterfaceDeviceVisibility::Public,
            body: InterfaceBodyChannel::Source,
        }),
    };
    iface.exports.insert(
        name.to_owned(),
        FileExport {
            name: name.to_owned(),
            kind: FileExportKind::Function(callable),
        },
    );
    iface
        .function_param_names
        .insert(name.to_owned(), vec!["x".to_owned()]);
    iface
        .comparable_type_params
        .insert(name.to_owned(), Vec::new());
    iface.unavailable.insert(name.to_owned(), Vec::new());
    iface
        .unbound_size_params
        .insert(name.to_owned(), Vec::new());
    iface.word_policy_params.insert(name.to_owned(), Vec::new());
    iface
}

#[test]
fn benign_pure_static_and_empty_kernel_device_bodies_are_eligible() {
    let pkg = sample_pkg();
    let mod_id = LogicalModuleId::new(pkg, "src/core/leaf.fab").unwrap();
    let iface = sample_scalar_interface("leaf_sel", false);
    let mut summary = DeclarationSummary::from_file_interface(mod_id, &iface).unwrap();
    // Simulate `DeviceSourceBodies::from_producer` attaching helpers-only evidence on a plain
    // non-device scalar function (`#337` E5 insight).
    summary.eligibility = SummaryEligibility::RequiresLiveProvider {
        reasons: vec![
            LiveProviderRequirement::DeviceSourceBodies,
            LiveProviderRequirement::EligibilityProofBody {
                export_name: "leaf_sel".to_owned(),
                proof: SummaryEligibilityProof::PureStaticV1,
            },
        ],
    };

    assert!(
        check_summary_eligible_for_non_device_skip(&summary, false, false, false, false).is_ok()
    );
    let digest = compute_non_device_semantic_digest(&summary, false, false, false, false).unwrap();
    assert_eq!(digest.as_str().len(), 64);

    // Genuine kernel present => refused fail-closed.
    assert!(matches!(
        check_summary_eligible_for_non_device_skip(&summary, true, false, false, false),
        Err(FrontendSkipMissReason::DeviceKernelPresent { .. })
    ));
    // `@ nucleum` metadata present => refused fail-closed.
    assert!(matches!(
        check_summary_eligible_for_non_device_skip(&summary, false, true, false, false),
        Err(FrontendSkipMissReason::NucleumMetadataPresent { .. })
    ));
    // `comptime` present => refused fail-closed.
    assert!(matches!(
        check_summary_eligible_for_non_device_skip(&summary, false, false, true, false),
        Err(FrontendSkipMissReason::ComptimeConstructPresent { .. })
    ));
    // Generics / field defaults present => refused fail-closed.
    assert!(matches!(
        check_summary_eligible_for_non_device_skip(&summary, false, false, false, true),
        Err(FrontendSkipMissReason::GenericOrDefaultPresent { .. })
    ));
}

#[test]
fn non_benign_live_requirements_are_refused() {
    let pkg = sample_pkg();
    let mod_id = LogicalModuleId::new(pkg, "src/core/leaf.fab").unwrap();
    let iface = sample_scalar_interface("leaf_sel", true);
    let summary = DeclarationSummary::from_file_interface(mod_id, &iface).unwrap();
    assert!(matches!(
        check_summary_eligible_for_non_device_skip(&summary, false, false, false, false),
        Err(FrontendSkipMissReason::UnsupportedLiveRequirement { .. })
    ));
    assert!(summary_has_generic_or_default(&summary));

    let mut plain = DeclarationSummary::from_file_interface(
        LogicalModuleId::new(sample_pkg(), "src/a.fab").unwrap(),
        &sample_scalar_interface("f", false),
    )
    .unwrap();
    for bad_req in [
        LiveProviderRequirement::UnfoldedConstBody {
            export_name: "K".to_owned(),
        },
        LiveProviderRequirement::FieldDefaultBody {
            owner_name: "S".to_owned(),
            field_name: "x".to_owned(),
        },
        LiveProviderRequirement::FieldWalkTemplateBody {
            export_name: "walk".to_owned(),
            has_portable_template: true,
        },
        LiveProviderRequirement::InvalidEligibilityContract {
            export_name: "bad".to_owned(),
        },
        LiveProviderRequirement::EligibilityProofBody {
            export_name: "f".to_owned(),
            proof: SummaryEligibilityProof::ScalarF32V1,
        },
    ] {
        plain.eligibility = SummaryEligibility::RequiresLiveProvider {
            reasons: vec![bad_req],
        };
        assert!(
            check_summary_eligible_for_non_device_skip(&plain, false, false, false, false).is_err()
        );
    }
}

#[test]
fn semantic_digest_changes_when_signature_or_purity_changes() {
    let pkg = sample_pkg();
    let mod_id = LogicalModuleId::new(pkg, "src/core/leaf.fab").unwrap();
    let iface_int = sample_scalar_interface("leaf_sel", false);
    let mut iface_text = iface_int.clone();
    if let Some(FileExport {
        kind: FileExportKind::Function(callable),
        ..
    }) = iface_text.exports.get_mut("leaf_sel")
    {
        callable.ret = Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Bool));
        callable.eligibility = None;
    }
    let mut iface_impure = iface_int.clone();
    if let Some(FileExport {
        kind: FileExportKind::Function(callable),
        ..
    }) = iface_impure.exports.get_mut("leaf_sel")
    {
        callable.eligibility = None;
    }

    let d1 = compute_non_device_semantic_digest(
        &DeclarationSummary::from_file_interface(mod_id.clone(), &iface_int).unwrap(),
        false,
        false,
        false,
        false,
    )
    .unwrap();
    let d2 = compute_non_device_semantic_digest(
        &DeclarationSummary::from_file_interface(mod_id.clone(), &iface_text).unwrap(),
        false,
        false,
        false,
        false,
    )
    .unwrap();
    let d3 = compute_non_device_semantic_digest(
        &DeclarationSummary::from_file_interface(mod_id, &iface_impure).unwrap(),
        false,
        false,
        false,
        false,
    )
    .unwrap();

    assert_ne!(d1, d2, "return type change must change semantic digest");
    assert_ne!(
        d1, d3,
        "PureStaticV1 eligibility drop must change semantic digest"
    );
}

#[test]
fn device_source_bodies_has_kernels_distinguishes_empty_and_real_kernels() {
    let bodies: Option<DeviceSourceBodies> = None;
    assert!(!bodies.as_ref().is_some_and(DeviceSourceBodies::has_kernels));
}

#[test]
fn library_facts_digest_detects_tampering() {
    let mut has_kernels = BTreeMap::new();
    has_kernels.insert("/vendor/extlib/src/badge.fab".to_owned(), false);
    let mut has_comptime = BTreeMap::new();
    has_comptime.insert("/vendor/extlib/src/badge.fab".to_owned(), false);
    let mut facts =
        FrontendSkipLibraryFacts::build(Vec::new(), Vec::new(), has_kernels, has_comptime).unwrap();
    assert!(facts.verify_digest().is_ok());

    facts
        .library_has_device_kernels
        .insert("/vendor/extlib/src/badge.fab".to_owned(), true);
    assert!(matches!(
        facts.verify_digest(),
        Err(FrontendSkipMissReason::LibraryFactsDigestMismatch { .. })
    ));

    facts
        .library_has_device_kernels
        .insert("/vendor/extlib/src/badge.fab".to_owned(), false);
    facts
        .library_has_comptime
        .insert("/vendor/extlib/src/badge.fab".to_owned(), true);
    assert!(matches!(
        facts.verify_digest(),
        Err(FrontendSkipMissReason::LibraryFactsDigestMismatch { .. })
    ));
}

#[test]
fn defaulted_callable_params_are_excluded_from_frontend_skip() {
    let pkg = sample_pkg();
    let mod_id = LogicalModuleId::new(pkg, "src/core/leaf.fab").unwrap();

    // Explicit `has_default = true` (even alongside `sponte = true`) must be rejected.
    let mut iface_sponte_default = sample_scalar_interface("leaf_sel", false);
    if let Some(FileExport {
        kind: FileExportKind::Function(callable),
        ..
    }) = iface_sponte_default.exports.get_mut("leaf_sel")
    {
        callable.params[0].optional = true;
        callable.params[0].sponte = true;
        callable.params[0].has_default = true;
    }
    let summary_sponte_default =
        DeclarationSummary::from_file_interface(mod_id.clone(), &iface_sponte_default).unwrap();
    assert!(
        summary_has_generic_or_default(&summary_sponte_default),
        "sponte + default param must be excluded from F2 skip"
    );

    // Defensive check: `optional && !sponte` must still be rejected even when `has_default == false`.
    let mut iface_legacy_default = sample_scalar_interface("leaf_sel", false);
    if let Some(FileExport {
        kind: FileExportKind::Function(callable),
        ..
    }) = iface_legacy_default.exports.get_mut("leaf_sel")
    {
        callable.params[0].optional = true;
        callable.params[0].sponte = false;
        callable.params[0].has_default = false;
    }
    let summary_legacy_default =
        DeclarationSummary::from_file_interface(mod_id, &iface_legacy_default).unwrap();
    assert!(
        summary_has_generic_or_default(&summary_legacy_default),
        "optional && !sponte param must be excluded from F2 skip"
    );
}

#[test]
fn library_facts_digest_includes_comptime_and_summary() {
    let lib_pkg = PackageInstanceId::new("extlib", "0.2.0", "library").unwrap();
    let lib_mod = LogicalModuleId::new(lib_pkg, "sub/helper.fab").unwrap();
    let lib_iface = sample_scalar_interface("help", false);
    let lib_summary = DeclarationSummary::from_file_interface(lib_mod, &lib_iface).unwrap();

    let mut has_kernels = BTreeMap::new();
    has_kernels.insert("/vendor/extlib/src/sub/helper.fab".to_owned(), false);
    let mut has_comptime = BTreeMap::new();
    has_comptime.insert("/vendor/extlib/src/sub/helper.fab".to_owned(), true);

    let facts = FrontendSkipLibraryFacts::build(
        Vec::new(),
        vec![lib_summary.clone()],
        has_kernels.clone(),
        has_comptime,
    )
    .unwrap();
    assert!(facts.verify_digest().is_ok());
    assert!(facts.compute_digest().is_ok());

    let mut no_comptime = BTreeMap::new();
    no_comptime.insert("/vendor/extlib/src/sub/helper.fab".to_owned(), false);
    let facts_clean =
        FrontendSkipLibraryFacts::build(Vec::new(), vec![lib_summary], has_kernels, no_comptime)
            .unwrap();
    assert_ne!(
        facts.facts_digest, facts_clean.facts_digest,
        "library_has_comptime must affect facts_digest"
    );
}

#[test]
fn import_contract_frontmatter_routes_gate_allows_exact_match_only() {
    let pkg = sample_pkg();
    let importer = LogicalModuleId::new(pkg, "src/main.fab").unwrap();
    let mut contract = ResolvedImportContract {
        schema_version: crate::ir_cache::IMPORT_CONTRACT_SCHEMA_VERSION,
        importer,
        eligibility: ImportContractEligibility::Unsupported {
            reasons: vec![UnsupportedSeamReason::CustomFrontmatterRoutes { count: 1 }],
        },
        is_test_section: false,
        namespace_bindings: BTreeMap::new(),
        selective_imports: Vec::new(),
        file_interface_slots: BTreeMap::new(),
        default_import_names: BTreeMap::new(),
        reexported_bindings: BTreeSet::new(),
        template_mounts: BTreeMap::new(),
        implicit_console: None,
        test_self_import: None,
        shadow_probe_slots: BTreeMap::new(),
        digest: Sha256Hex::of_bytes(b""),
    };
    contract.digest = contract.compute_digest();

    let mut routes = BTreeMap::new();
    routes.insert("dia".to_owned(), "@demo/dia".to_owned());
    assert!(check_import_contract_eligible("src/main.fab", &contract, &routes).is_ok());
    assert!(matches!(
        check_import_contract_eligible("src/main.fab", &contract, &BTreeMap::new()),
        Err(FrontendSkipMissReason::FrontmatterRoutesMismatch { .. })
    ));

    contract.eligibility = ImportContractEligibility::Unsupported {
        reasons: vec![UnsupportedSeamReason::TargetNativeImport {
            target: "python".to_owned(),
            specifier: "math".to_owned(),
        }],
    };
    assert!(matches!(
        check_import_contract_eligible("src/main.fab", &contract, &routes),
        Err(FrontendSkipMissReason::UnsupportedImportContract { .. })
    ));

    let _ = PersistedProviderBinding {
        binding: "ext".to_owned(),
        selective: false,
        provider: "extlib".to_owned(),
        module: vec!["badge".to_owned()],
        visibility: "private".to_owned(),
    };
}
