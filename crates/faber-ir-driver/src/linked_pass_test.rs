//! Companion tests for linked in-process HIR pass dispatch (`#4868`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use faber_cli::emitter_protocol::faber_emitter_api::{
    self, EmitterError, InProcessPass, PassInput, PassOutput, PassRequest, get_pass, register_pass,
    register_pass_if_absent, register_passes, registered_passes,
};
use faber_cli::emitter_protocol::{HIR_SCHEMA, PROTOCOL_MAJOR};
use faber_cli::exit_status;
use radix::module::syntax::CallablePosture;
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirField, HirFunction, HirId, HirItem, HirItemKind,
    HirLiteral, HirModule, HirPresentation, HirStatement, HirStatementKind, HirStruct,
    LibraryRegistry,
};
use radix_hir_fhir::emitter_package::{
    EmitterImport, EmitterModule, EmitterPackage, EmitterProvider,
};
use radix_hir_fhir::pass_package::{PackagePassDelta, PassPackageErrorKind};
use radix_hir_fhir::{
    AdmittedPassDelta, DisplayTokensWire, EligibilityReasonWire, EligibilityStatusWire,
    ExternalDefExpectation, ExternalDefKind, ExternalDefinitionMap, FileExportSnapshot,
    FileInterfaceSnapshot, FunctionEligibilityWire, FunctionFactTableWire,
    FunctionProvenanceTableWire, HirArtifact, InterfaceLibraryIdentityWire, KernelEligibilityWire,
    PassResultErrorKind, ResolverSnapshot, SCHEMA_VERSION, SourceIdentity, encode_sexp,
    wire_shape_hash,
};
use radix_lexer::{Span, Symbol};
use radix_types::{
    DefId, FuncSig, NumericWidth, Primitive, Type, TypeId, TypeTable, TypeTableSnapshot,
    USER_DEF_ID_BASE,
};

use super::*;
use crate::pass_pipeline::{
    PassPipelineErrorKind, execute_unit_pass_pipeline, execute_unit_pass_pipeline_tracked,
};
use crate::pass_plan::{PassPlanOptions, plan_hir_pass_chain_with};

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);
static NEXT_UNIT_CALL: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "faber-linked-pass-{label}-{}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        drop(fs::remove_dir_all(&self.0));
    }
}

fn expr_span() -> Span {
    Span::new(31, 43)
}

fn sha_fill(ch: char) -> String {
    std::iter::repeat_n(ch, 64).collect()
}

fn push_type(snapshot: &TypeTableSnapshot, ty: Type) -> (TypeTableSnapshot, TypeId) {
    let mut types = snapshot.types().to_vec();
    let id = TypeId(u32::try_from(types.len()).expect("type table fits u32"));
    types.push(ty);
    let updated = TypeTableSnapshot::from_parts(
        types,
        snapshot.indices().to_vec(),
        snapshot.unspecified_shape(),
        snapshot.next_index_var(),
        snapshot.authored_bits(),
        snapshot.authored_page_width(),
    )
    .with_assoc_size_value_indices(snapshot.assoc_size_value_indices().to_vec())
    .with_forwarded_builtin_policy_words(snapshot.forwarded_builtin_policy_words().to_vec());
    (updated, id)
}

fn intern(artifact: &mut HirArtifact, name: &str) -> Symbol {
    if let Some(pos) = artifact.interner.iter().position(|entry| entry == name) {
        return Symbol(u32::try_from(pos).expect("interner fits u32"));
    }
    let idx = u32::try_from(artifact.interner.len()).expect("interner fits u32");
    artifact.interner.push(name.to_owned());
    Symbol(idx)
}

fn scalar_i32_return_artifact_for(
    relative_path: &str,
    content_hash: &str,
    fn_name: &str,
    initial_value: u64,
    fn_def: DefId,
) -> HirArtifact {
    let mut type_table = TypeTable::new();
    let ret_ty = type_table.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I32));

    let item = HirItem {
        annotations: Vec::new(),
        id: HirId(0),
        def_id: fn_def,
        kind: HirItemKind::Function(Box::new(HirFunction {
            name: Symbol(0),
            type_params: Vec::new(),
            params: Vec::new(),
            cli_args: None,
            ret_ty: Some(ret_ty),
            err_ty: None,
            body: Some(HirBlock::simple(
                vec![HirStatement {
                    id: HirId(10),
                    kind: HirStatementKind::Return(Some(HirExpression {
                        id: HirId(11),
                        kind: HirExpressionKind::Literal(HirLiteral::Int(initial_value)),
                        ty: Some(ret_ty),
                        span: expr_span(),
                    })),
                    span: Span::new(24, 44),
                }],
                None,
                Span::new(20, 47),
            )),
            posture: CallablePosture::SyncFinite,
            is_async: false,
            is_generator: false,
            is_kernel: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
            is_arena: false,
        })),
        span: Span::new(10, 48),
    };

    HirArtifact {
        schema_version: SCHEMA_VERSION,
        portable_policy: String::new(),
        shape_hash: wire_shape_hash(),
        source_identity: SourceIdentity {
            content_hash: content_hash.to_owned(),
            relative_path: relative_path.to_owned(),
        },
        hir: HirModule {
            items: vec![item],
            entry: None,
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        },
        presentation: HirPresentation::empty(),
        cli_program: None,
        types: type_table.snapshot(),
        authored_wide_int: None,
        resolved_generic_calls: Vec::new(),
        conversion_policy_verdicts: Vec::new(),
        radix_lanes: Vec::new(),
        interner: vec![fn_name.to_owned(), "linked_pass_marker".to_owned()],
        resolver: ResolverSnapshot {
            namespace_exports: Vec::new(),
            file_interfaces: Vec::new(),
            used_namespaces: Vec::new(),
            imported_nominal_types: Vec::new(),
            ambiguous_imported_nominal_types: Vec::new(),
            conversion_rows: Vec::new(),
            module_bindings: Vec::new(),
            selective_shader_contract_roles: Vec::new(),
        },
        libraries: LibraryRegistry::default(),
        function_facts: FunctionFactTableWire {
            entries: Vec::new(),
            entry: None,
        },
        resolved_uses: Vec::new(),
        analysis_stamp: 77,
        gpu_builtins: Vec::new(),
        capability_provenance: FunctionProvenanceTableWire::default(),
        provider_units: BTreeMap::new(),
        local_constant_facts: Vec::new(),
        shape_obligations: radix_hir_fhir::ShapeObligationTableWire::default(),
        contract_roles: radix_hir_fhir::ContractRolesWire::default(),
        kernel_requirements: radix_hir_fhir::KernelRequirementsWire::default(),
        kernel_eligibility: KernelEligibilityWire {
            functions: vec![(
                fn_def,
                FunctionEligibilityWire {
                    status: EligibilityStatusWire::Unproven,
                    reasons: vec![EligibilityReasonWire::MissingBody],
                    dependencies: Vec::new(),
                },
            )],
        },
        tensor_edge_policies: radix_hir_fhir::TensorEdgePolicyTableWire::default(),
        display_tokens: DisplayTokensWire {
            true_: "true".to_owned(),
            false_: "false".to_owned(),
            none: "none".to_owned(),
            tuple: "tuple".to_owned(),
        },
        conversation_constructor: None,
        discard_binding_exprs: Vec::new(),
        callable_discipline: Vec::new(),
        deprecations: radix_hir::HirDeprecationTable::default(),
    }
}

fn scalar_i32_return_artifact(initial_value: u64) -> HirArtifact {
    scalar_i32_return_artifact_for(
        "src/linked_unit.fab",
        &sha_fill('1'),
        "entry_fn",
        initial_value,
        DefId(USER_DEF_ID_BASE + 1),
    )
}

fn read_return_int_literal(artifact: &HirArtifact) -> Option<u64> {
    let HirItemKind::Function(function) = &artifact.hir.items.first()?.kind else {
        return None;
    };
    let body = function.body.as_ref()?;
    let stmt = body.statements.first()?;
    let HirStatementKind::Return(Some(expr)) = &stmt.kind else {
        return None;
    };
    let HirExpressionKind::Literal(HirLiteral::Int(value)) = expr.kind else {
        return None;
    };
    Some(value)
}

fn with_return_int_literal(input: &HirArtifact, new_value: u64) -> HirArtifact {
    let mut updated = input.clone();
    let HirItemKind::Function(function) = &mut updated.hir.items[0].kind else {
        panic!("expected function item");
    };
    let body = function.body.as_mut().expect("function body");
    let HirStatementKind::Return(Some(expr)) = &mut body.statements[0].kind else {
        panic!("expected return statement");
    };
    expr.kind = HirExpressionKind::Literal(HirLiteral::Int(new_value));
    updated
}

fn pass_caps_json(name: &str) -> String {
    let shape = wire_shape_hash();
    format!(
        r#"{{"protocol_version":{PROTOCOL_MAJOR},"role":"pass","name":"{name}","description":"test pass {name}","supports_package":true,"deterministic":true,"cacheable":true,"input":{{"tier":"hir","schema_version":{HIR_SCHEMA},"shape_hash":"{shape}"}},"output":{{"tier":"hir","schema_version":{HIR_SCHEMA},"shape_hash":"{shape}"}}}}"#,
    )
}

#[cfg(unix)]
fn write_executable(dir: &Path, file_name: &str, script: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    fs::create_dir_all(dir).expect("create pass dir");
    let path = dir.join(file_name);
    fs::write(&path, script).expect("write executable");
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).expect("chmod +x");
    path
}

#[cfg(unix)]
fn shell_quote(path: &Path) -> String {
    let raw = path.to_string_lossy();
    format!("'{}'", raw.replace('\'', "'\\''"))
}

#[cfg(unix)]
fn install_external_pass(dir: &Path, name: &str, transform_body: &str, log_file: Option<&Path>) {
    fs::create_dir_all(dir).expect("create pass dir");
    let caps_path = dir.join(format!("{name}.caps.json"));
    fs::write(&caps_path, pass_caps_json(name)).expect("write caps");
    let log_stmt = log_file.map_or_else(String::new, |log| {
        format!("printf '%s\\n' \"$1\" >> {}\n", shell_quote(log))
    });
    let script = format!(
        "#!/bin/sh\ncase \"$1\" in\n  capabilities)\n    cat {}\n    ;;\n  transform)\n    {log_stmt}    {transform_body}\n    ;;\n  *)\n    echo \"unexpected verb: $1\" >&2\n    exit 64\n    ;;\nesac\n",
        shell_quote(&caps_path)
    );
    drop(write_executable(
        dir,
        &format!("faber-pass-{name}"),
        &script,
    ));
}

#[derive(Clone, Copy)]
enum UnitPassOp {
    Identity,
    AddOne,
    Double,
    Refuse,
    WrongI64,
    WrongString,
    UnexpectedDocument,
    UnexpectedPackageWritten,
    PanicTrap,
    BadTypeId,
    OutOfRangeInt,
    UnsupportedDelta,
    MutatedStamp,
    DocumentFallbackAddOne,
}

struct TestLinkedUnitPass {
    name: &'static str,
    op: UnitPassOp,
    supports_sealed: bool,
    calls: AtomicU64,
}

impl TestLinkedUnitPass {
    const fn new(name: &'static str, op: UnitPassOp) -> Self {
        Self {
            name,
            op,
            supports_sealed: true,
            calls: AtomicU64::new(0),
        }
    }

    const fn text_only(name: &'static str, op: UnitPassOp) -> Self {
        Self {
            name,
            op,
            supports_sealed: false,
            calls: AtomicU64::new(0),
        }
    }
}

impl InProcessPass for TestLinkedUnitPass {
    fn name(&self) -> &'static str {
        self.name
    }

    fn supports_sealed_ir(&self) -> bool {
        self.supports_sealed
    }

    fn capabilities_json(&self) -> Result<String, EmitterError> {
        Ok(pass_caps_json(self.name))
    }

    fn transform(&self, request: PassRequest<'_>) -> Result<PassOutput, EmitterError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        if !self.supports_sealed {
            let PassInput::Document(doc) = request.input else {
                return Err(EmitterError::usage(self.name, "expected document input"));
            };
            let (_, artifact) = crate::pass_process::decode_hir_unit_document(doc)
                .map_err(|msg| EmitterError::usage(self.name, msg))?;
            let current = read_return_int_literal(&artifact).unwrap_or(0);
            let updated = with_return_int_literal(&artifact, current + 1);
            let out_doc = crate::pass_process::encode_hir_unit_document(None, &updated)
                .map_err(|msg| EmitterError::usage(self.name, msg))?;
            return Ok(PassOutput::Document(out_doc));
        }

        let PassInput::SealedIr(any) = request.input else {
            return Err(EmitterError::usage(self.name, "expected sealed IR input"));
        };
        let input = any
            .downcast_ref::<HirArtifact>()
            .ok_or_else(|| EmitterError::usage(self.name, "expected &HirArtifact sealed IR"))?;

        match self.op {
            UnitPassOp::Identity => Ok(PassOutput::Unchanged),
            UnitPassOp::AddOne => {
                let current = read_return_int_literal(input).unwrap_or(0);
                Ok(PassOutput::SealedIr(Box::new(with_return_int_literal(
                    input,
                    current + 1,
                ))))
            }
            UnitPassOp::Double => {
                let current = read_return_int_literal(input).unwrap_or(0);
                Ok(PassOutput::SealedIr(Box::new(with_return_int_literal(
                    input,
                    current * 2,
                ))))
            }
            UnitPassOp::Refuse => Err(EmitterError::refusal(
                65,
                self.name,
                "unsupported",
                "linked_unit_refused",
                "function",
                "refused by linked unit pass",
            )),
            UnitPassOp::WrongI64 => Ok(PassOutput::SealedIr(Box::new(42_i64))),
            UnitPassOp::WrongString => Ok(PassOutput::SealedIr(Box::new("wrong"))),
            UnitPassOp::UnexpectedDocument => Ok(PassOutput::Document(
                "+++ sexp hir\n(unexpected)\n".to_owned(),
            )),
            UnitPassOp::UnexpectedPackageWritten => Ok(PassOutput::PackageWritten),
            UnitPassOp::PanicTrap => panic!("simulated linked pass trap"),
            UnitPassOp::BadTypeId => {
                let mut bad = input.clone();
                if let HirItemKind::Function(func) = &mut bad.hir.items[0].kind
                    && let Some(body) = func.body.as_mut()
                    && let HirStatementKind::Return(Some(expr)) = &mut body.statements[0].kind
                {
                    expr.ty = Some(TypeId(99_999));
                }
                Ok(PassOutput::SealedIr(Box::new(bad)))
            }
            UnitPassOp::OutOfRangeInt => Ok(PassOutput::SealedIr(Box::new(
                with_return_int_literal(input, 9_999_999_999),
            ))),
            UnitPassOp::UnsupportedDelta => {
                let mut bad = input.clone();
                if let HirItemKind::Function(func) = &mut bad.hir.items[0].kind
                    && let Some(body) = func.body.as_mut()
                    && let HirStatementKind::Return(Some(expr)) = body.statements[0].kind.clone()
                {
                    body.statements[0].kind = HirStatementKind::Expr(expr);
                }
                Ok(PassOutput::SealedIr(Box::new(bad)))
            }
            UnitPassOp::MutatedStamp => {
                let mut bad = input.clone();
                bad.analysis_stamp += 1;
                Ok(PassOutput::SealedIr(Box::new(bad)))
            }
            UnitPassOp::DocumentFallbackAddOne => unreachable!(),
        }
    }
}

static LINKED_IDENTITY: TestLinkedUnitPass =
    TestLinkedUnitPass::new("lp-identity-4868", UnitPassOp::Identity);
static LINKED_ADD1: TestLinkedUnitPass =
    TestLinkedUnitPass::new("lp-add1-4868", UnitPassOp::AddOne);
static LINKED_DOUBLE: TestLinkedUnitPass =
    TestLinkedUnitPass::new("lp-double-4868", UnitPassOp::Double);
static LINKED_REFUSE: TestLinkedUnitPass =
    TestLinkedUnitPass::new("lp-refuse-4868", UnitPassOp::Refuse);
static LINKED_TEXT_ONLY: TestLinkedUnitPass =
    TestLinkedUnitPass::text_only("lp-doc-add1-4868", UnitPassOp::DocumentFallbackAddOne);
static LINKED_WRONG_I64: TestLinkedUnitPass =
    TestLinkedUnitPass::new("lp-wrong-i64-4868", UnitPassOp::WrongI64);
static LINKED_WRONG_STR: TestLinkedUnitPass =
    TestLinkedUnitPass::new("lp-wrong-str-4868", UnitPassOp::WrongString);
static LINKED_UNEXPECTED_DOC: TestLinkedUnitPass =
    TestLinkedUnitPass::new("lp-unexpected-doc-4868", UnitPassOp::UnexpectedDocument);
static LINKED_UNEXPECTED_PKG: TestLinkedUnitPass = TestLinkedUnitPass::new(
    "lp-unexpected-pkg-4868",
    UnitPassOp::UnexpectedPackageWritten,
);
static LINKED_PANIC: TestLinkedUnitPass =
    TestLinkedUnitPass::new("lp-panic-4868", UnitPassOp::PanicTrap);
static LINKED_BAD_TYPE: TestLinkedUnitPass =
    TestLinkedUnitPass::new("lp-bad-type-4868", UnitPassOp::BadTypeId);
static LINKED_OOB_INT: TestLinkedUnitPass =
    TestLinkedUnitPass::new("lp-oob-int-4868", UnitPassOp::OutOfRangeInt);
static LINKED_BAD_DELTA: TestLinkedUnitPass =
    TestLinkedUnitPass::new("lp-bad-delta-4868", UnitPassOp::UnsupportedDelta);
static LINKED_MUTATED_STAMP: TestLinkedUnitPass =
    TestLinkedUnitPass::new("lp-mutated-stamp-4868", UnitPassOp::MutatedStamp);
static LINKED_STAGE2_SENTINEL: TestLinkedUnitPass =
    TestLinkedUnitPass::new("lp-stage2-sentinel-4868", UnitPassOp::Double);

fn register_unit_test_passes() {
    register_passes(&[
        &LINKED_IDENTITY,
        &LINKED_ADD1,
        &LINKED_DOUBLE,
        &LINKED_REFUSE,
        &LINKED_TEXT_ONLY,
        &LINKED_WRONG_I64,
        &LINKED_WRONG_STR,
        &LINKED_UNEXPECTED_DOC,
        &LINKED_UNEXPECTED_PKG,
        &LINKED_PANIC,
        &LINKED_BAD_TYPE,
        &LINKED_OOB_INT,
        &LINKED_BAD_DELTA,
        &LINKED_MUTATED_STAMP,
        &LINKED_STAGE2_SENTINEL,
    ]);
}

#[cfg(unix)]
fn install_stub_package_emitter(dir: &Path, target: &str) {
    fs::create_dir_all(dir).expect("create emitter dir");
    let shape = wire_shape_hash();
    let caps_path = dir.join(format!("{target}.emitter.caps.json"));
    let caps = format!(
        r#"{{"protocol_version":{PROTOCOL_MAJOR},"target":"{target}","description":"mock {target}","output_extension":"out","supports_package":true,"input_tiers":[{{"tier":"hir","schema_version":{HIR_SCHEMA},"shape_hash":"{shape}"}}]}}"#
    );
    fs::write(&caps_path, caps).expect("write emitter caps");
    let script = format!(
        "#!/bin/sh\ncase \"$1\" in\n  capabilities)\n    cat {}\n    ;;\n  *)\n    echo \"unexpected verb: $1\" >&2\n    exit 64\n    ;;\nesac\n",
        shell_quote(&caps_path)
    );
    drop(write_executable(
        dir,
        &format!("faber-emit-{target}"),
        &script,
    ));
}

fn linked_plan(passes: &[&str], package: bool) -> PassPlan {
    let opts = PassPlanOptions {
        pass_search_dirs: Some(Vec::new()),
        resolve_linked_with_search_dirs: true,
        ..PassPlanOptions::default()
    };
    plan_hir_pass_chain_with(passes, "hir", package, &opts).expect("plan linked passes")
}

#[cfg(unix)]
fn linked_pkg_plan(emitter_dir: &Path, passes: &[&str]) -> PassPlan {
    install_stub_package_emitter(emitter_dir, "pkgstub");
    let opts = PassPlanOptions {
        pass_search_dirs: Some(Vec::new()),
        resolve_linked_with_search_dirs: true,
        emitter_search_dirs: Some(vec![emitter_dir.to_path_buf()]),
        ..PassPlanOptions::default()
    };
    plan_hir_pass_chain_with(passes, "pkgstub", true, &opts).expect("plan linked package passes")
}

#[test]
fn linked_pass_wholly_linked_unit_chain_runs_with_zero_sexp_roundtrip() {
    register_unit_test_passes();
    let initial = scalar_i32_return_artifact(3);
    let initial_snapshot = initial.clone();

    // 1. [linked_add1, linked_double] -> (3 + 1) * 2 = 8 with 0 encodes/decodes.
    let plan = linked_plan(&[LINKED_ADD1.name, LINKED_DOUBLE.name], false);
    let (output, counters) =
        execute_unit_pass_pipeline_tracked(&plan, &initial, TransformLimits::default())
            .expect("wholly linked unit chain succeeds");

    assert_eq!(counters.sexp_encodes, 0);
    assert_eq!(counters.sexp_decodes, 0);
    assert_eq!(counters.linked_sealed_calls, 2);
    assert_eq!(counters.linked_document_calls, 0);
    assert_eq!(counters.external_process_calls, 0);
    assert_eq!(read_return_int_literal(&output.artifact), Some(8));
    assert!(output.loaded.is_some());
    assert_eq!(output.stages.len(), 2);
    assert!(output.stages[0].provider.in_process);
    assert!(output.stages[1].provider.in_process);
    assert_eq!(initial, initial_snapshot);

    // 2. [linked_identity] -> Unchanged, 0 encodes/decodes.
    let id_plan = linked_plan(&[LINKED_IDENTITY.name], false);
    let (id_out, id_counters) =
        execute_unit_pass_pipeline_tracked(&id_plan, &initial, TransformLimits::default())
            .expect("wholly linked identity succeeds");
    assert_eq!(id_counters.sexp_encodes, 0);
    assert_eq!(id_counters.sexp_decodes, 0);
    assert_eq!(id_counters.linked_sealed_calls, 1);
    assert_eq!(id_out.stages.len(), 1);
    assert_eq!(id_out.stages[0].delta, AdmittedPassDelta::Identity);
    assert_eq!(id_out.initial_content_hash, id_out.final_content_hash);
    assert_eq!(read_return_int_literal(&id_out.artifact), Some(3));
}

#[cfg(unix)]
#[test]
fn linked_pass_exact_equivalence_with_external_executables() {
    register_unit_test_passes();
    let tmp = TempDir::new("equiv");
    let pass_dir = tmp.path().join("passes");

    // External scripts implementing exact add1 (+1), double (*2), and identity (cat)
    // over the single-literal HIR fixture.
    let add1_script = r#"
doc=$(cat)
val=$(printf '%s' "$doc" | sed -n 's/.*(int \([0-9][0-9]*\)).*/\1/p' | head -n 1)
next=$((val + 1))
printf '%s\n' "$doc" | sed "s/(int $val)/(int $next)/g"
"#;
    let double_script = r#"
doc=$(cat)
val=$(printf '%s' "$doc" | sed -n 's/.*(int \([0-9][0-9]*\)).*/\1/p' | head -n 1)
next=$((val * 2))
printf '%s\n' "$doc" | sed "s/(int $val)/(int $next)/g"
"#;
    install_external_pass(&pass_dir, "ext_add1", add1_script, None);
    install_external_pass(&pass_dir, "ext_double", double_script, None);
    install_external_pass(&pass_dir, "ext_identity", "cat", None);
    install_external_pass(
        &pass_dir,
        "ext_refuse",
        "printf '{\"kind\":\"refusal\",\"category\":\"unsupported\",\"issue\":\"ext_refused\",\"target\":\"hir\",\"shape\":\"function\",\"message\":\"refused by external unit pass\"}\\n' >&2\nexit 65",
        None,
    );

    let ext_opts = PassPlanOptions {
        pass_search_dirs: Some(vec![pass_dir]),
        ..PassPlanOptions::default()
    };

    let initial = scalar_i32_return_artifact(3);

    let cases: &[(&[&str], &[&str], u64)] = &[
        (
            &[LINKED_ADD1.name, LINKED_DOUBLE.name],
            &["ext_add1", "ext_double"],
            8,
        ),
        (
            &[LINKED_DOUBLE.name, LINKED_ADD1.name],
            &["ext_double", "ext_add1"],
            7,
        ),
        (
            &[LINKED_ADD1.name, LINKED_ADD1.name],
            &["ext_add1", "ext_add1"],
            5,
        ),
        (&[LINKED_IDENTITY.name], &["ext_identity"], 3),
    ];

    for &(linked_names, ext_names, expected_val) in cases {
        let l_plan = linked_plan(linked_names, false);
        let e_plan =
            plan_hir_pass_chain_with(ext_names, "hir", false, &ext_opts).expect("plan external");

        let (l_out, l_counters) =
            execute_unit_pass_pipeline_tracked(&l_plan, &initial, TransformLimits::default())
                .expect("linked chain executes");
        let (e_out, e_counters) =
            execute_unit_pass_pipeline_tracked(&e_plan, &initial, TransformLimits::default())
                .expect("external chain executes");

        assert_eq!(read_return_int_literal(&l_out.artifact), Some(expected_val));
        assert_eq!(read_return_int_literal(&e_out.artifact), Some(expected_val));
        assert_eq!(l_out.artifact, e_out.artifact);
        assert_eq!(
            encode_sexp(&l_out.artifact).expect("encode linked"),
            encode_sexp(&e_out.artifact).expect("encode external")
        );
        assert_eq!(l_out.initial_content_hash, e_out.initial_content_hash);
        assert_eq!(l_out.final_content_hash, e_out.final_content_hash);
        assert_eq!(l_out.stages.len(), e_out.stages.len());
        for (ls, es) in l_out.stages.iter().zip(e_out.stages.iter()) {
            assert_eq!(ls.stage_index, es.stage_index);
            assert_eq!(ls.input_content_hash, es.input_content_hash);
            assert_eq!(ls.output_content_hash, es.output_content_hash);
            assert_eq!(ls.delta, es.delta);
        }

        assert_eq!(l_counters.sexp_encodes, 0);
        assert_eq!(l_counters.sexp_decodes, 0);
        assert_eq!(l_counters.linked_sealed_calls, linked_names.len() as u64);
        assert_eq!(e_counters.sexp_encodes, ext_names.len() as u64);
        assert_eq!(e_counters.sexp_decodes, ext_names.len() as u64);
        assert_eq!(e_counters.external_process_calls, ext_names.len() as u64);
    }

    // Error / refusal parity between linked and external providers.
    let l_refuse_plan = linked_plan(&[LINKED_ADD1.name, LINKED_REFUSE.name], false);
    let e_refuse_plan =
        plan_hir_pass_chain_with(&["ext_add1", "ext_refuse"], "hir", false, &ext_opts)
            .expect("plan refuse external");

    let l_err = execute_unit_pass_pipeline(&l_refuse_plan, &initial, TransformLimits::default())
        .expect_err("linked refusal fails");
    let e_err = execute_unit_pass_pipeline(&e_refuse_plan, &initial, TransformLimits::default())
        .expect_err("external refusal fails");

    assert_eq!(l_err.kind, e_err.kind);
    assert_eq!(l_err.stage_index, Some(1));
    assert_eq!(l_err.stage_index, e_err.stage_index);
    assert_eq!(l_err.status, exit_status::DATA_ERROR);
    assert_eq!(l_err.status, e_err.status);
    let l_proc = l_err.process_error.as_ref().expect("linked process err");
    let e_proc = e_err.process_error.as_ref().expect("external process err");
    assert_eq!(l_proc.kind, PassProcessErrorKind::Refusal);
    assert_eq!(l_proc.kind, e_proc.kind);
    assert_eq!(l_proc.refusals.len(), 1);
    assert_eq!(e_proc.refusals.len(), 1);
    assert_eq!(l_proc.refusals[0].category, e_proc.refusals[0].category);
}

#[cfg(unix)]
#[test]
fn linked_pass_mixed_linked_and_external_chains_in_both_orders() {
    register_unit_test_passes();
    let tmp = TempDir::new("mixed");
    let pass_dir = tmp.path().join("passes");
    let ext_log = tmp.path().join("ext.log");

    let add1_script = r#"
doc=$(cat)
val=$(printf '%s' "$doc" | sed -n 's/.*(int \([0-9][0-9]*\)).*/\1/p' | head -n 1)
next=$((val + 1))
printf '%s\n' "$doc" | sed "s/(int $val)/(int $next)/g"
"#;
    let double_script = r#"
doc=$(cat)
val=$(printf '%s' "$doc" | sed -n 's/.*(int \([0-9][0-9]*\)).*/\1/p' | head -n 1)
next=$((val * 2))
printf '%s\n' "$doc" | sed "s/(int $val)/(int $next)/g"
"#;
    install_external_pass(&pass_dir, "mix_ext_add1", add1_script, Some(&ext_log));
    install_external_pass(&pass_dir, "mix_ext_double", double_script, Some(&ext_log));

    let mixed_opts = PassPlanOptions {
        pass_search_dirs: Some(vec![pass_dir]),
        resolve_linked_with_search_dirs: true,
        ..PassPlanOptions::default()
    };

    let initial = scalar_i32_return_artifact(3);

    // Order 1: [linked_add1, external_double] -> (3 + 1) * 2 = 8
    let plan_le = plan_hir_pass_chain_with(
        &[LINKED_ADD1.name, "mix_ext_double"],
        "hir",
        false,
        &mixed_opts,
    )
    .expect("plan [linked, external]");
    let (out_le, cnt_le) =
        execute_unit_pass_pipeline_tracked(&plan_le, &initial, TransformLimits::default())
            .expect("[linked, external] succeeds");

    assert_eq!(read_return_int_literal(&out_le.artifact), Some(8));
    assert!(out_le.stages[0].provider.in_process);
    assert!(!out_le.stages[1].provider.in_process);
    assert_eq!(
        cnt_le,
        PassTransportCounters {
            sexp_encodes: 1,
            sexp_decodes: 1,
            linked_sealed_calls: 1,
            linked_document_calls: 0,
            external_process_calls: 1,
        }
    );

    // Order 2: [external_add1, linked_double] -> (3 + 1) * 2 = 8
    let plan_el = plan_hir_pass_chain_with(
        &["mix_ext_add1", LINKED_DOUBLE.name],
        "hir",
        false,
        &mixed_opts,
    )
    .expect("plan [external, linked]");
    let (out_el, cnt_el) =
        execute_unit_pass_pipeline_tracked(&plan_el, &initial, TransformLimits::default())
            .expect("[external, linked] succeeds");

    assert_eq!(read_return_int_literal(&out_el.artifact), Some(8));
    assert!(!out_el.stages[0].provider.in_process);
    assert!(out_el.stages[1].provider.in_process);
    assert_eq!(
        cnt_el,
        PassTransportCounters {
            sexp_encodes: 1,
            sexp_decodes: 1,
            linked_sealed_calls: 1,
            linked_document_calls: 0,
            external_process_calls: 1,
        }
    );

    // Identical output bytes and hashes across both mixed orders!
    assert_eq!(out_le.artifact, out_el.artifact);
    assert_eq!(
        encode_sexp(&out_le.artifact).expect("encode le"),
        encode_sexp(&out_el.artifact).expect("encode el")
    );
    assert_eq!(out_le.final_content_hash, out_el.final_content_hash);
    assert_eq!(
        fs::read_to_string(&ext_log).expect("ext log"),
        "transform\ntransform\n"
    );

    // Text-only linked pass (`supports_sealed_ir() == false`) + sealed linked pass:
    // serializes only at the text-only pass boundary.
    let doc_plus_sealed = linked_plan(&[LINKED_TEXT_ONLY.name, LINKED_DOUBLE.name], false);
    let (out_ds, cnt_ds) =
        execute_unit_pass_pipeline_tracked(&doc_plus_sealed, &initial, TransformLimits::default())
            .expect("[doc_linked, sealed_linked] succeeds");
    assert_eq!(read_return_int_literal(&out_ds.artifact), Some(8));
    assert_eq!(
        cnt_ds,
        PassTransportCounters {
            sexp_encodes: 1,
            sexp_decodes: 1,
            linked_sealed_calls: 1,
            linked_document_calls: 1,
            external_process_calls: 0,
        }
    );
}

#[test]
fn linked_pass_rejects_wrong_sealed_payload_type_unexpected_variant_and_panic() {
    register_unit_test_passes();
    let initial = scalar_i32_return_artifact(3);
    let initial_snapshot = initial.clone();

    for bad_pass in [
        LINKED_WRONG_I64.name,
        LINKED_WRONG_STR.name,
        LINKED_UNEXPECTED_DOC.name,
        LINKED_UNEXPECTED_PKG.name,
    ] {
        let plan = linked_plan(&[bad_pass, LINKED_STAGE2_SENTINEL.name], false);
        let err = execute_unit_pass_pipeline(&plan, &initial, TransformLimits::default())
            .expect_err("wrong sealed payload or output variant must fail");

        assert_eq!(err.kind, PassPipelineErrorKind::StageExecution);
        assert_eq!(err.stage_index, Some(0));
        assert_eq!(err.requested_name.as_deref(), Some(bad_pass));
        assert_eq!(err.status, exit_status::DATA_ERROR);
        let proc_err = err.process_error.as_ref().expect("process error");
        assert_eq!(proc_err.kind, PassProcessErrorKind::InvalidOutput);
        assert!(proc_err.reason.contains(bad_pass));
        assert_eq!(
            LINKED_STAGE2_SENTINEL.calls.load(Ordering::Relaxed),
            0,
            "stage 2 must never run after wrong SealedIr payload"
        );
        assert_eq!(initial, initial_snapshot);
    }

    // Panic inside linked pass is caught cleanly and halts before stage 2.
    let panic_plan = linked_plan(&[LINKED_PANIC.name, LINKED_STAGE2_SENTINEL.name], false);
    let panic_err = execute_unit_pass_pipeline(&panic_plan, &initial, TransformLimits::default())
        .expect_err("panic in linked pass must be caught as StageExecution");
    assert_eq!(panic_err.kind, PassPipelineErrorKind::StageExecution);
    assert_eq!(panic_err.stage_index, Some(0));
    let proc_err = panic_err.process_error.as_ref().expect("process error");
    assert_eq!(proc_err.kind, PassProcessErrorKind::ExecutionFailed);
    assert!(proc_err.reason.contains("simulated linked pass trap"));
    assert_eq!(LINKED_STAGE2_SENTINEL.calls.load(Ordering::Relaxed), 0);
}

#[test]
fn linked_pass_c1_rejects_invalid_refs_and_deltas_before_stage_two() {
    register_unit_test_passes();
    let initial = scalar_i32_return_artifact(3);
    let initial_snapshot = initial.clone();

    let bad_cases = [
        (LINKED_BAD_TYPE.name, PassResultErrorKind::ArtifactIntegrity),
        (
            LINKED_OOB_INT.name,
            PassResultErrorKind::IntegerLiteralOutOfRange,
        ),
        (
            LINKED_BAD_DELTA.name,
            PassResultErrorKind::UnsupportedSemanticDelta,
        ),
        (
            LINKED_MUTATED_STAMP.name,
            PassResultErrorKind::RetainedFactMutation,
        ),
    ];

    for (bad_pass, expected_c1_kind) in bad_cases {
        let plan = linked_plan(&[bad_pass, LINKED_STAGE2_SENTINEL.name], false);
        let err = execute_unit_pass_pipeline(&plan, &initial, TransformLimits::default())
            .expect_err("C1 must reject invalid linked pass output");

        assert_eq!(err.kind, PassPipelineErrorKind::ValidationRejected);
        assert_eq!(err.stage_index, Some(0));
        assert_eq!(err.requested_name.as_deref(), Some(bad_pass));
        assert_eq!(err.source_path, "src/linked_unit.fab");
        let val_err = err.validation_error.as_ref().expect("C1 validation error");
        assert_eq!(val_err.kind, expected_c1_kind);
        assert_eq!(
            LINKED_STAGE2_SENTINEL.calls.load(Ordering::Relaxed),
            0,
            "stage 2 must never run after C1 rejection"
        );
        assert_eq!(initial, initial_snapshot);
    }
}

fn empty_interface(identity: InterfaceLibraryIdentityWire) -> FileInterfaceSnapshot {
    FileInterfaceSnapshot {
        eligibility_contracts: Vec::new(),
        device_contracts: Vec::new(),
        exports: Vec::new(),
        unavailable: Vec::new(),
        const_values: Vec::new(),
        const_members: Vec::new(),
        canonical_exports: Vec::new(),
        tensor_edge_policy_requirements: Vec::new(),
        field_walk_templates: Vec::new(),
        air_callables: Vec::new(),
        identity: Some(identity),
        shader_contract_roles: Vec::new(),
        module_deprecation: None,
        deprecated: Vec::new(),
        deprecated_members: Vec::new(),
    }
}

fn attach_local_import_interface(
    consumer: &mut HirArtifact,
    binding: &str,
    owner_segments: &[&str],
    exported_fn_name: &str,
    ext_struct_def: (&str, DefId),
) {
    let ns_sym = intern(consumer, binding);
    let fn_sym = intern(consumer, exported_fn_name);
    let (types, ret_ty) = push_type(&consumer.types, Type::Struct(ext_struct_def.1));
    consumer.types = types;

    let mut iface = empty_interface(InterfaceLibraryIdentityWire {
        provider: binding.to_owned(),
        package: None,
        module_path: owner_segments.iter().map(|s| (*s).to_owned()).collect(),
    });
    iface.exports.push((
        fn_sym,
        FileExportSnapshot::Function(FuncSig {
            type_params: Vec::new(),
            params: Vec::new(),
            ret: ret_ty,
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        }),
    ));
    consumer.resolver.file_interfaces.push((ns_sym, iface));
}

fn add_struct_item(artifact: &mut HirArtifact, struct_name: &str, def_id: DefId, hir_id: HirId) {
    let name_sym = intern(artifact, struct_name);
    let field_sym = intern(artifact, "value");
    let (types, i32_ty) = push_type(
        &artifact.types,
        Type::SizedNumeric(Primitive::Int, NumericWidth::I32),
    );
    artifact.types = types;
    artifact.hir.items.push(HirItem {
        id: hir_id,
        def_id,
        annotations: Vec::new(),
        kind: HirItemKind::Struct(HirStruct {
            name: name_sym,
            type_params: Vec::new(),
            fields: vec![HirField {
                def_id: DefId(def_id.0 + 1),
                name: field_sym,
                ty: i32_ty,
                modifier: None,
                sponte: false,
                annotations: Vec::new(),
                init: None,
                span: Span::new(50, 60),
            }],
            methods: Vec::new(),
            implements: Vec::new(),
        }),
        span: Span::new(49, 65),
    });
}

struct MultiModuleFixture {
    package: EmitterPackage,
    artifacts: Vec<HirArtifact>,
    external_defs: BTreeMap<String, ExternalDefinitionMap>,
}

fn two_module_package_fixture() -> MultiModuleFixture {
    let colliding_local_def = DefId(USER_DEF_ID_BASE + 1);
    let ext_node_def = DefId(USER_DEF_ID_BASE + 500);

    let mut helper = scalar_i32_return_artifact_for(
        "src/helper.fab",
        &sha_fill('1'),
        "compute",
        10,
        colliding_local_def,
    );
    add_struct_item(&mut helper, "Node", DefId(USER_DEF_ID_BASE + 2), HirId(20));

    let mut main = scalar_i32_return_artifact_for(
        "src/main.fab",
        &sha_fill('2'),
        "main",
        0,
        colliding_local_def,
    );
    attach_local_import_interface(
        &mut main,
        "helper",
        &["helper"],
        "compute",
        ("Node", ext_node_def),
    );

    let package = EmitterPackage {
        version: 1,
        manifest: Some("[package]\nname = \"linked_pkg\"\n".to_owned()),
        entry: Some("src/main.fab".to_owned()),
        device: None,
        test_focus: None,
        modules: vec![
            EmitterModule {
                source: "src/main.fab".to_owned(),
                segments: vec!["main".to_owned()],
                document: "module-0.fab".to_owned(),
                imports: vec![EmitterImport {
                    binding: "helper".to_owned(),
                    source: "src/helper.fab".to_owned(),
                }],
                providers: vec![EmitterProvider {
                    binding: "io".to_owned(),
                    selective: false,
                    provider: "norma".to_owned(),
                    module: vec!["io".to_owned()],
                    visibility: "public".to_owned(),
                }],
                module_digest: Some(sha_fill('a')),
                kind: "module".to_owned(),
                owner: None,
                unit_id: None,
            },
            EmitterModule {
                source: "src/helper.fab".to_owned(),
                segments: vec!["helper".to_owned()],
                document: "module-1.fab".to_owned(),
                imports: Vec::new(),
                providers: Vec::new(),
                module_digest: Some(sha_fill('b')),
                kind: "module".to_owned(),
                owner: None,
                unit_id: None,
            },
        ],
    };

    let mut main_ext = ExternalDefinitionMap::new();
    main_ext
        .insert(
            ext_node_def,
            ExternalDefExpectation {
                kind: ExternalDefKind::Struct,
                provider: "src/helper.fab".to_owned(),
                target: "struct:Node".to_owned(),
            },
        )
        .expect("valid external struct");
    let mut external_defs = BTreeMap::new();
    external_defs.insert("src/main.fab".to_owned(), main_ext);

    MultiModuleFixture {
        package,
        artifacts: vec![main, helper],
        external_defs,
    }
}

#[derive(Clone, Copy)]
enum PkgPassOp {
    Identity,
    HelperAddOne,
    HelperDouble,
    WrongI64,
    WrongUnitArtifact,
    UnexpectedDocument,
    TamperProviderOwnership,
    TamperDependencyGraph,
    InvalidCrossModuleRef,
    OutOfRangeHelperLiteral,
}

struct TestLinkedPackagePass {
    name: &'static str,
    op: PkgPassOp,
    calls: AtomicU64,
}

impl TestLinkedPackagePass {
    const fn new(name: &'static str, op: PkgPassOp) -> Self {
        Self {
            name,
            op,
            calls: AtomicU64::new(0),
        }
    }
}

impl InProcessPass for TestLinkedPackagePass {
    fn name(&self) -> &'static str {
        self.name
    }

    fn supports_sealed_ir(&self) -> bool {
        true
    }

    fn capabilities_json(&self) -> Result<String, EmitterError> {
        Ok(pass_caps_json(self.name))
    }

    fn transform(&self, request: PassRequest<'_>) -> Result<PassOutput, EmitterError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let PassInput::SealedIr(any) = request.input else {
            return Err(EmitterError::usage(self.name, "expected sealed IR input"));
        };
        let input = any
            .downcast_ref::<SealedHirPackage>()
            .ok_or_else(|| EmitterError::usage(self.name, "expected &SealedHirPackage"))?;

        match self.op {
            PkgPassOp::Identity => Ok(PassOutput::Unchanged),
            PkgPassOp::HelperAddOne => {
                let mut next = input.clone();
                let current = read_return_int_literal(&next.artifacts[1]).unwrap_or(0);
                next.artifacts[1] = with_return_int_literal(&next.artifacts[1], current + 1);
                Ok(PassOutput::SealedIr(Box::new(next)))
            }
            PkgPassOp::HelperDouble => {
                let mut next = input.clone();
                let current = read_return_int_literal(&next.artifacts[1]).unwrap_or(0);
                next.artifacts[1] = with_return_int_literal(&next.artifacts[1], current * 2);
                Ok(PassOutput::SealedIr(Box::new(next)))
            }
            PkgPassOp::WrongI64 => Ok(PassOutput::SealedIr(Box::new(99_i64))),
            PkgPassOp::WrongUnitArtifact => {
                Ok(PassOutput::SealedIr(Box::new(input.artifacts[0].clone())))
            }
            PkgPassOp::UnexpectedDocument => {
                Ok(PassOutput::Document("+++ sexp hir\n(bad)\n".to_owned()))
            }
            PkgPassOp::TamperProviderOwnership => {
                let mut bad = input.clone();
                bad.package.modules[0].providers[0].provider = "forged-provider".to_owned();
                Ok(PassOutput::SealedIr(Box::new(bad)))
            }
            PkgPassOp::TamperDependencyGraph => {
                let mut bad = input.clone();
                bad.package.modules[0].imports.clear();
                Ok(PassOutput::SealedIr(Box::new(bad)))
            }
            PkgPassOp::InvalidCrossModuleRef => {
                let mut bad = input.clone();
                // Mutate exported `compute` return type inside main's local import interface,
                // violating cross-module export signature coherence in D1.
                let (types, i64_ty) = push_type(
                    &bad.artifacts[0].types,
                    Type::SizedNumeric(Primitive::Int, NumericWidth::I64),
                );
                bad.artifacts[0].types = types;
                if let Some((_, iface)) = bad.artifacts[0].resolver.file_interfaces.first_mut()
                    && let Some((_, FileExportSnapshot::Function(sig))) = iface.exports.first_mut()
                {
                    sig.ret = i64_ty;
                }
                Ok(PassOutput::SealedIr(Box::new(bad)))
            }
            PkgPassOp::OutOfRangeHelperLiteral => {
                let mut bad = input.clone();
                bad.artifacts[1] = with_return_int_literal(&bad.artifacts[1], 9_999_999_999);
                Ok(PassOutput::SealedIr(Box::new(bad)))
            }
        }
    }
}

static PKG_IDENTITY: TestLinkedPackagePass =
    TestLinkedPackagePass::new("lp-pkg-identity-4868", PkgPassOp::Identity);
static PKG_HELPER_ADD1: TestLinkedPackagePass =
    TestLinkedPackagePass::new("lp-pkg-helper-add1-4868", PkgPassOp::HelperAddOne);
static PKG_HELPER_DOUBLE: TestLinkedPackagePass =
    TestLinkedPackagePass::new("lp-pkg-helper-double-4868", PkgPassOp::HelperDouble);
static PKG_WRONG_I64: TestLinkedPackagePass =
    TestLinkedPackagePass::new("lp-pkg-wrong-i64-4868", PkgPassOp::WrongI64);
static PKG_WRONG_UNIT: TestLinkedPackagePass =
    TestLinkedPackagePass::new("lp-pkg-wrong-unit-4868", PkgPassOp::WrongUnitArtifact);
static PKG_UNEXPECTED_DOC: TestLinkedPackagePass =
    TestLinkedPackagePass::new("lp-pkg-unexpected-doc-4868", PkgPassOp::UnexpectedDocument);
static PKG_TAMPER_PROVIDER: TestLinkedPackagePass = TestLinkedPackagePass::new(
    "lp-pkg-tamper-provider-4868",
    PkgPassOp::TamperProviderOwnership,
);
static PKG_TAMPER_DEP: TestLinkedPackagePass =
    TestLinkedPackagePass::new("lp-pkg-tamper-dep-4868", PkgPassOp::TamperDependencyGraph);
static PKG_BAD_CROSS_REF: TestLinkedPackagePass = TestLinkedPackagePass::new(
    "lp-pkg-bad-cross-ref-4868",
    PkgPassOp::InvalidCrossModuleRef,
);
static PKG_OOB_HELPER: TestLinkedPackagePass =
    TestLinkedPackagePass::new("lp-pkg-oob-helper-4868", PkgPassOp::OutOfRangeHelperLiteral);
static PKG_STAGE2_SENTINEL: TestLinkedPackagePass =
    TestLinkedPackagePass::new("lp-pkg-stage2-sentinel-4868", PkgPassOp::HelperDouble);

fn register_package_test_passes() {
    register_passes(&[
        &PKG_IDENTITY,
        &PKG_HELPER_ADD1,
        &PKG_HELPER_DOUBLE,
        &PKG_WRONG_I64,
        &PKG_WRONG_UNIT,
        &PKG_UNEXPECTED_DOC,
        &PKG_TAMPER_PROVIDER,
        &PKG_TAMPER_DEP,
        &PKG_BAD_CROSS_REF,
        &PKG_OOB_HELPER,
        &PKG_STAGE2_SENTINEL,
    ]);
}

#[cfg(unix)]
#[test]
fn linked_pass_package_multi_module_zero_sexp_roundtrip_and_digest_coherence() {
    register_package_test_passes();
    let tmp = TempDir::new("pkg-multi-module");
    let fixture = two_module_package_fixture();
    let initial_pkg = fixture.package.clone();
    let initial_arts = fixture.artifacts.clone();

    // 1. Multi-stage linked package pass chain: helper 10 -> 11 -> 22, main untouched.
    let plan = linked_pkg_plan(tmp.path(), &[PKG_HELPER_ADD1.name, PKG_HELPER_DOUBLE.name]);
    let (output, counters) = execute_package_pass_pipeline_tracked(
        &plan,
        &fixture.package,
        &fixture.artifacts,
        Some(&fixture.external_defs),
        TransformLimits::default(),
    )
    .expect("multi-module linked package pipeline succeeds");

    assert_eq!(counters.sexp_encodes, 0);
    assert_eq!(counters.sexp_decodes, 0);
    assert_eq!(counters.linked_sealed_calls, 2);
    assert_eq!(counters.linked_document_calls, 0);
    assert_eq!(counters.external_process_calls, 0);

    assert_eq!(output.package.entry, initial_pkg.entry);
    assert_eq!(
        output.package.modules[0].providers,
        initial_pkg.modules[0].providers
    );
    assert_eq!(
        output.package.modules[0].imports,
        initial_pkg.modules[0].imports
    );
    assert_eq!(output.loaded_units.as_ref().map(Vec::len), Some(2));
    assert_eq!(read_return_int_literal(&output.artifacts[0]), Some(0));
    assert_eq!(read_return_int_literal(&output.artifacts[1]), Some(22));
    // Untouched `main` preserves its digest and content hash; edited `helper` updates both.
    assert_eq!(
        output.package.modules[0].module_digest,
        initial_pkg.modules[0].module_digest
    );
    assert_ne!(
        output.package.modules[1].module_digest,
        initial_pkg.modules[1].module_digest
    );
    assert_eq!(
        output.artifacts[0].source_identity.content_hash,
        initial_arts[0].source_identity.content_hash
    );
    assert_ne!(
        output.artifacts[1].source_identity.content_hash,
        initial_arts[1].source_identity.content_hash
    );
    assert_eq!(
        output.stages[0].delta,
        PackagePassDelta::Transformed {
            edited_modules: vec!["src/helper.fab".to_owned()],
        }
    );
    assert_eq!(
        output.stages[1].delta,
        PackagePassDelta::Transformed {
            edited_modules: vec!["src/helper.fab".to_owned()],
        }
    );
    assert_eq!(fixture.package, initial_pkg);
    assert_eq!(fixture.artifacts, initial_arts);

    // 2. Identity package pass (`PassOutput::Unchanged`).
    let id_plan = linked_pkg_plan(tmp.path(), &[PKG_IDENTITY.name]);
    let (id_out, id_counters) = execute_package_pass_pipeline_tracked(
        &id_plan,
        &fixture.package,
        &fixture.artifacts,
        Some(&fixture.external_defs),
        TransformLimits::default(),
    )
    .expect("linked package identity succeeds");
    assert_eq!(id_counters.sexp_encodes, 0);
    assert_eq!(id_counters.sexp_decodes, 0);
    assert_eq!(id_counters.linked_sealed_calls, 1);
    assert_eq!(id_out.stages[0].delta, PackagePassDelta::Identity);
    assert_eq!(id_out.package, initial_pkg);
}

#[cfg(unix)]
#[test]
fn linked_pass_package_rejects_wrong_payload_and_d1_violations_before_next_stage() {
    register_package_test_passes();
    let tmp = TempDir::new("pkg-reject");
    let fixture = two_module_package_fixture();
    let initial_pkg = fixture.package.clone();
    let initial_arts = fixture.artifacts.clone();

    // 1. Wrong SealedIr payload types / unexpected output variants rejected before D1 / stage 2.
    for bad_pass in [
        PKG_WRONG_I64.name,
        PKG_WRONG_UNIT.name,
        PKG_UNEXPECTED_DOC.name,
    ] {
        let plan = linked_pkg_plan(tmp.path(), &[bad_pass, PKG_STAGE2_SENTINEL.name]);
        let err = execute_package_pass_pipeline(
            &plan,
            &fixture.package,
            &fixture.artifacts,
            Some(&fixture.external_defs),
            TransformLimits::default(),
        )
        .expect_err("wrong sealed package payload must fail before D1");

        assert_eq!(err.kind, PackagePassPipelineErrorKind::StageExecution);
        assert_eq!(err.stage_index, Some(0));
        let proc_err = err.process_error.as_ref().expect("process error");
        assert_eq!(proc_err.kind, PassProcessErrorKind::InvalidOutput);
        assert!(proc_err.reason.contains(bad_pass));
        assert_eq!(PKG_STAGE2_SENTINEL.calls.load(Ordering::Relaxed), 0);
    }

    // 2. D1 rejections (tampered provider ownership, tampered dependency graph,
    //    invalid cross-module signature, out-of-range module literal).
    let d1_cases = [
        (
            PKG_TAMPER_PROVIDER.name,
            PassPackageErrorKind::MutatedProviderOwnership,
        ),
        (
            PKG_TAMPER_DEP.name,
            PassPackageErrorKind::MutatedDependencyGraph,
        ),
        (
            PKG_BAD_CROSS_REF.name,
            PassPackageErrorKind::UnitValidationFailed,
        ),
        (
            PKG_OOB_HELPER.name,
            PassPackageErrorKind::UnitValidationFailed,
        ),
    ];

    for (bad_pass, expected_d1_kind) in d1_cases {
        let plan = linked_pkg_plan(tmp.path(), &[bad_pass, PKG_STAGE2_SENTINEL.name]);
        let err = execute_package_pass_pipeline(
            &plan,
            &fixture.package,
            &fixture.artifacts,
            Some(&fixture.external_defs),
            TransformLimits::default(),
        )
        .expect_err("D1 must reject tampered package output");

        assert_eq!(err.kind, PackagePassPipelineErrorKind::ValidationRejected);
        assert_eq!(err.stage_index, Some(0));
        let pkg_err = err.package_error.as_ref().expect("D1 package error");
        assert_eq!(pkg_err.kind, expected_d1_kind);
        assert_eq!(
            PKG_STAGE2_SENTINEL.calls.load(Ordering::Relaxed),
            0,
            "stage 2 must never execute after D1 rejection"
        );
        assert_eq!(fixture.package, initial_pkg);
        assert_eq!(fixture.artifacts, initial_arts);
    }

    // 3. Invalid cross-module external reference (`ExternalReferenceViolation`) caught by D1.
    let mut forged_defs = fixture.external_defs.clone();
    forged_defs
        .get_mut("src/main.fab")
        .expect("main external defs")
        .insert(
            DefId(USER_DEF_ID_BASE + 555),
            ExternalDefExpectation {
                kind: ExternalDefKind::Struct,
                provider: "src/helper.fab".to_owned(),
                target: "struct:Phantom".to_owned(),
            },
        )
        .expect("insert forged external def");
    let cross_ref_plan =
        linked_pkg_plan(tmp.path(), &[PKG_IDENTITY.name, PKG_STAGE2_SENTINEL.name]);
    let err_cross = execute_package_pass_pipeline(
        &cross_ref_plan,
        &fixture.package,
        &fixture.artifacts,
        Some(&forged_defs),
        TransformLimits::default(),
    )
    .expect_err("D1 must reject forged cross-module external reference");
    assert_eq!(
        err_cross.kind,
        PackagePassPipelineErrorKind::ValidationRejected
    );
    assert_eq!(err_cross.stage_index, Some(0));
    assert_eq!(
        err_cross
            .package_error
            .as_ref()
            .expect("D1 package error")
            .kind,
        PassPackageErrorKind::ExternalReferenceViolation
    );
    assert_eq!(PKG_STAGE2_SENTINEL.calls.load(Ordering::Relaxed), 0);
}

#[cfg(unix)]
fn install_external_pkg_helper_pass(
    dir: &Path,
    name: &str,
    awk_expr: &str,
    log_path: &Path,
) -> PathBuf {
    fs::create_dir_all(dir).expect("create pass dir");
    let shape = wire_shape_hash();
    let caps_path = dir.join(format!("{name}.pass.caps.json"));
    let caps = format!(
        r#"{{"protocol_version":{PROTOCOL_MAJOR},"role":"pass","name":"{name}","description":"external pkg pass {name}","supports_package":true,"deterministic":true,"cacheable":true,"input":{{"tier":"hir","schema_version":{HIR_SCHEMA},"shape_hash":"{shape}"}},"output":{{"tier":"hir","schema_version":{HIR_SCHEMA},"shape_hash":"{shape}"}}}}"#
    );
    fs::write(&caps_path, caps).expect("write pass caps");
    let script = format!(
        "#!/bin/sh\ncase \"$1\" in\n  capabilities)\n    cat {}\n    ;;\n  transform)\n    if [ \"$2\" != \"--package\" ] || [ \"$4\" != \"--out-dir\" ]; then\n      echo \"bad args: $*\" >&2\n      exit 64\n    fi\n    in_dir=\"$3\"\n    out_dir=\"$5\"\n    printf 'transform\\n' >> {}\n    cp \"$in_dir/package.json\" \"$out_dir/package.json\"\n    cp \"$in_dir/module-0.fab\" \"$out_dir/module-0.fab\"\n    awk '{{\n      if (match($0, /\\(literal \\(int [0-9]+\\)\\)/)) {{\n        before = substr($0, 1, RSTART - 1)\n        seg = substr($0, RSTART, RLENGTH)\n        after = substr($0, RSTART + RLENGTH)\n        sub(/\\(literal \\(int /, \"\", seg)\n        sub(/\\)\\)/, \"\", seg)\n        val = {awk_expr}\n        printf \"%s(literal (int %d))%s\\n\", before, val, after\n      }} else {{\n        print $0\n      }}\n    }}' \"$in_dir/module-1.fab\" > \"$out_dir/module-1.fab\"\n    ;;\n  *)\n    echo \"unexpected verb: $1\" >&2\n    exit 64\n    ;;\nesac\n",
        shell_quote(&caps_path),
        shell_quote(log_path),
    );
    write_executable(dir, &format!("faber-pass-{name}"), &script)
}

#[cfg(unix)]
#[test]
fn dispatching_package_pass_pipeline_supports_external_and_mixed_chains() {
    register_package_test_passes();
    let tmp = TempDir::new("pkg-dispatching-mixed");
    let pass_dir = tmp.path().join("passes");
    let emitter_dir = tmp.path().join("emitters");
    install_stub_package_emitter(&emitter_dir, "pkgstub");

    let ext_log = tmp.path().join("ext.log");
    install_external_pkg_helper_pass(&pass_dir, "pkg_ext_add1", "seg + 1", &ext_log);

    let fixture = two_module_package_fixture();
    let mixed_opts = PassPlanOptions {
        pass_search_dirs: Some(vec![pass_dir]),
        resolve_linked_with_search_dirs: true,
        emitter_search_dirs: Some(vec![emitter_dir]),
        ..PassPlanOptions::default()
    };

    // 1. Purely external package pass: helper 10 -> 11.
    let ext_only_plan = plan_hir_pass_chain_with(&["pkg_ext_add1"], "pkgstub", true, &mixed_opts)
        .expect("plan external-only package pass");
    let (ext_out, ext_cnt) = execute_package_pass_pipeline_tracked(
        &ext_only_plan,
        &fixture.package,
        &fixture.artifacts,
        Some(&fixture.external_defs),
        TransformLimits::default(),
    )
    .expect("external-only package pass succeeds");
    assert_eq!(read_return_int_literal(&ext_out.artifacts[0]), Some(0));
    assert_eq!(read_return_int_literal(&ext_out.artifacts[1]), Some(11));
    assert_eq!(
        ext_cnt,
        PassTransportCounters {
            sexp_encodes: 2,
            sexp_decodes: 2,
            linked_sealed_calls: 0,
            linked_document_calls: 0,
            external_process_calls: 1,
        }
    );

    // 2. Mixed [linked_add1, external_add1, linked_double] -> ((10 + 1) + 1) * 2 = 24.
    let plan_lel = plan_hir_pass_chain_with(
        &[PKG_HELPER_ADD1.name, "pkg_ext_add1", PKG_HELPER_DOUBLE.name],
        "pkgstub",
        true,
        &mixed_opts,
    )
    .expect("plan [linked, external, linked]");
    let (out_lel, cnt_lel) = execute_package_pass_pipeline_tracked(
        &plan_lel,
        &fixture.package,
        &fixture.artifacts,
        Some(&fixture.external_defs),
        TransformLimits::default(),
    )
    .expect("mixed [linked, external, linked] succeeds");
    assert_eq!(read_return_int_literal(&out_lel.artifacts[0]), Some(0));
    assert_eq!(read_return_int_literal(&out_lel.artifacts[1]), Some(24));
    assert!(out_lel.stages[0].provider.in_process);
    assert!(!out_lel.stages[1].provider.in_process);
    assert!(out_lel.stages[2].provider.in_process);
    assert_eq!(
        cnt_lel,
        PassTransportCounters {
            sexp_encodes: 2,
            sexp_decodes: 2,
            linked_sealed_calls: 2,
            linked_document_calls: 0,
            external_process_calls: 1,
        }
    );

    // 3. Mixed [external_add1, linked_double] -> (10 + 1) * 2 = 22.
    let plan_el = plan_hir_pass_chain_with(
        &["pkg_ext_add1", PKG_HELPER_DOUBLE.name],
        "pkgstub",
        true,
        &mixed_opts,
    )
    .expect("plan [external, linked]");
    let (out_el, cnt_el) = execute_package_pass_pipeline_tracked(
        &plan_el,
        &fixture.package,
        &fixture.artifacts,
        Some(&fixture.external_defs),
        TransformLimits::default(),
    )
    .expect("mixed [external, linked] succeeds");
    assert_eq!(read_return_int_literal(&out_el.artifacts[0]), Some(0));
    assert_eq!(read_return_int_literal(&out_el.artifacts[1]), Some(22));
    assert!(!out_el.stages[0].provider.in_process);
    assert!(out_el.stages[1].provider.in_process);
    assert_eq!(
        cnt_el,
        PassTransportCounters {
            sexp_encodes: 2,
            sexp_decodes: 2,
            linked_sealed_calls: 1,
            linked_document_calls: 0,
            external_process_calls: 1,
        }
    );

    // 4. Forged external_defs rejected at the external stage with ValidationRejected.
    let mut forged_defs = fixture.external_defs.clone();
    forged_defs
        .get_mut("src/main.fab")
        .expect("main external defs")
        .insert(
            DefId(USER_DEF_ID_BASE + 777),
            ExternalDefExpectation {
                kind: ExternalDefKind::Struct,
                provider: "src/helper.fab".to_owned(),
                target: "struct:Phantom".to_owned(),
            },
        )
        .expect("insert forged external def");
    let err = execute_package_pass_pipeline(
        &plan_el,
        &fixture.package,
        &fixture.artifacts,
        Some(&forged_defs),
        TransformLimits::default(),
    )
    .expect_err("forged external_defs must fail external stage with ValidationRejected");
    assert_eq!(err.kind, PackagePassPipelineErrorKind::ValidationRejected);
    assert_eq!(err.stage_index, Some(0));
    assert_eq!(
        err.package_error.as_ref().expect("D1 error").kind,
        PassPackageErrorKind::ExternalReferenceViolation
    );
}

#[test]
fn linked_pass_registration_collision_replacement_and_idempotency() {
    struct CollidePassA;
    impl InProcessPass for CollidePassA {
        fn name(&self) -> &'static str {
            "lp-collision-4868"
        }
        fn supports_sealed_ir(&self) -> bool {
            true
        }
        fn capabilities_json(&self) -> Result<String, EmitterError> {
            Ok(pass_caps_json(self.name()))
        }
        fn transform(&self, _request: PassRequest<'_>) -> Result<PassOutput, EmitterError> {
            Ok(PassOutput::Unchanged)
        }
    }

    struct CollidePassB;
    impl InProcessPass for CollidePassB {
        fn name(&self) -> &'static str {
            "lp-collision-4868"
        }
        fn supports_sealed_ir(&self) -> bool {
            true
        }
        fn capabilities_json(&self) -> Result<String, EmitterError> {
            Ok(pass_caps_json(self.name()))
        }
        fn transform(&self, request: PassRequest<'_>) -> Result<PassOutput, EmitterError> {
            let PassInput::SealedIr(any) = request.input else {
                return Err(EmitterError::usage(self.name(), "expected sealed IR"));
            };
            let input = any
                .downcast_ref::<HirArtifact>()
                .ok_or_else(|| EmitterError::usage(self.name(), "expected HirArtifact"))?;
            let current = read_return_int_literal(input).unwrap_or(0);
            Ok(PassOutput::SealedIr(Box::new(with_return_int_literal(
                input,
                current + 10,
            ))))
        }
    }

    static PASS_A: CollidePassA = CollidePassA;
    static PASS_B: CollidePassB = CollidePassB;

    let call_id = NEXT_UNIT_CALL.fetch_add(1, Ordering::Relaxed);
    let _ = call_id;

    // First install succeeds; colliding install_if_absent is rejected idempotently.
    assert!(register_pass_if_absent(&PASS_A));
    assert!(!register_pass_if_absent(&PASS_B));
    assert!(get_pass("lp-collision-4868").is_some());

    let initial = scalar_i32_return_artifact(3);
    let plan = linked_plan(&["lp-collision-4868"], false);
    let out_a = execute_unit_pass_pipeline(&plan, &initial, TransformLimits::default())
        .expect("PASS_A preserved by register_pass_if_absent");
    assert_eq!(read_return_int_literal(&out_a.artifact), Some(3));

    // Explicit `register_pass` replaces the handler cleanly without duplicating names.
    register_pass(&PASS_B);
    let out_b = execute_unit_pass_pipeline(&plan, &initial, TransformLimits::default())
        .expect("PASS_B replaces PASS_A");
    assert_eq!(read_return_int_literal(&out_b.artifact), Some(13));
    assert_eq!(
        registered_passes()
            .into_iter()
            .filter(|name| *name == "lp-collision-4868")
            .count(),
        1
    );

    // `faber_emitter_api::get` (emitter registry) remains completely independent.
    assert!(faber_emitter_api::get("lp-collision-4868").is_none());
}
