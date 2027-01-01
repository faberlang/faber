//! Companion tests for isolated package-mode external HIR pass transport (`#4862`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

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
    ResolverSnapshot, SCHEMA_VERSION, SourceIdentity, wire_shape_hash,
};
use radix_lexer::{Span, Symbol};
use radix_types::{
    DefId, FuncSig, NumericWidth, Primitive, Type, TypeId, TypeTable, TypeTableSnapshot,
    USER_DEF_ID_BASE,
};

use super::*;
use crate::pass_plan::{PassPlanOptions, ProbeLimits, plan_hir_pass_chain_with};

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "faber-pass-pkg-test-{label}-{}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create test temp dir");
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

fn i32_func_artifact(
    relative_path: &str,
    content_hash: &str,
    fn_name: &str,
    literal_value: u64,
    local_def_id: DefId,
) -> HirArtifact {
    let mut type_table = TypeTable::new();
    let i32_ty = type_table.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I32));

    let item = HirItem {
        annotations: Vec::new(),
        id: HirId(0),
        def_id: local_def_id,
        kind: HirItemKind::Function(Box::new(HirFunction {
            name: Symbol(0),
            type_params: Vec::new(),
            params: Vec::new(),
            cli_args: None,
            ret_ty: Some(i32_ty),
            err_ty: None,
            body: Some(HirBlock::simple(
                vec![HirStatement {
                    id: HirId(10),
                    kind: HirStatementKind::Return(Some(HirExpression {
                        id: HirId(11),
                        kind: HirExpressionKind::Literal(HirLiteral::Int(literal_value)),
                        ty: Some(i32_ty),
                        span: Span::new(31, 43),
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
        interner: vec![fn_name.to_owned(), "pkg_transport_sentinel".to_owned()],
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
        analysis_stamp: 19,
        gpu_builtins: Vec::new(),
        capability_provenance: FunctionProvenanceTableWire::default(),
        provider_units: BTreeMap::new(),
        local_constant_facts: Vec::new(),
        shape_obligations: radix_hir_fhir::ShapeObligationTableWire::default(),
        contract_roles: radix_hir_fhir::ContractRolesWire::default(),
        kernel_requirements: radix_hir_fhir::KernelRequirementsWire::default(),
        kernel_eligibility: KernelEligibilityWire {
            functions: vec![(
                local_def_id,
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
        deprecations: Default::default(),
    }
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

fn attach_local_import_interface(
    consumer: &mut HirArtifact,
    binding: &str,
    owner_segments: &[&str],
    exported_fn_name: &str,
    ext_struct_def: Option<(&str, DefId)>,
) {
    let ns_sym = intern(consumer, binding);
    let fn_sym = intern(consumer, exported_fn_name);
    let ret_ty = if let Some((_, ext_def)) = ext_struct_def {
        let (types, ty) = push_type(&consumer.types, Type::Struct(ext_def));
        consumer.types = types;
        ty
    } else {
        let (types, ty) = push_type(
            &consumer.types,
            Type::SizedNumeric(Primitive::Int, NumericWidth::I32),
        );
        consumer.types = types;
        ty
    };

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

fn first_return_int(artifact: &HirArtifact) -> Option<u64> {
    let HirItemKind::Function(function) = &artifact.hir.items.first()?.kind else {
        return None;
    };
    let body = function.body.as_ref()?;
    let stmt = body.statements.first()?;
    let HirStatementKind::Return(Some(expr)) = &stmt.kind else {
        return None;
    };
    let HirExpressionKind::Literal(HirLiteral::Int(v)) = expr.kind else {
        return None;
    };
    Some(v)
}

struct PackageFixture {
    package: EmitterPackage,
    units: Vec<HirArtifact>,
    external_defs: BTreeMap<String, ExternalDefinitionMap>,
}

fn two_module_fixture() -> PackageFixture {
    let colliding_local_def = DefId(USER_DEF_ID_BASE + 1);
    let ext_node_def = DefId(USER_DEF_ID_BASE + 500);

    let mut helper = i32_func_artifact(
        "src/helper.fab",
        &sha_fill('1'),
        "compute",
        10,
        colliding_local_def,
    );
    add_struct_item(&mut helper, "Node", DefId(USER_DEF_ID_BASE + 2), HirId(20));

    let mut main = i32_func_artifact(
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
        Some(("Node", ext_node_def)),
    );

    let package = EmitterPackage {
        version: 1,
        manifest: Some("[package]\nname = \"two_mod\"\n".to_owned()),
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

    PackageFixture {
        package,
        units: vec![main, helper],
        external_defs,
    }
}

fn four_module_diamond_fixture() -> PackageFixture {
    let colliding_local_def = DefId(USER_DEF_ID_BASE + 1);
    let ext_base_struct = DefId(USER_DEF_ID_BASE + 700);
    let ext_left_fn = DefId(USER_DEF_ID_BASE + 701);
    let ext_right_fn = DefId(USER_DEF_ID_BASE + 702);

    let mut base = i32_func_artifact(
        "src/base.fab",
        &sha_fill('3'),
        "compute",
        5,
        colliding_local_def,
    );
    add_struct_item(
        &mut base,
        "BasePayload",
        DefId(USER_DEF_ID_BASE + 2),
        HirId(20),
    );

    let mut left = i32_func_artifact(
        "src/left.fab",
        &sha_fill('4'),
        "compute",
        11,
        colliding_local_def,
    );
    attach_local_import_interface(
        &mut left,
        "base",
        &["base"],
        "compute",
        Some(("BasePayload", ext_base_struct)),
    );

    let mut right = i32_func_artifact(
        "src/right.fab",
        &sha_fill('5'),
        "compute",
        22,
        colliding_local_def,
    );
    attach_local_import_interface(
        &mut right,
        "base",
        &["base"],
        "compute",
        Some(("BasePayload", ext_base_struct)),
    );

    let mut entry = i32_func_artifact(
        "src/entry.fab",
        &sha_fill('6'),
        "main",
        0,
        colliding_local_def,
    );
    attach_local_import_interface(&mut entry, "left", &["left"], "compute", None);
    attach_local_import_interface(&mut entry, "right", &["right"], "compute", None);
    let (entry_types, _) = push_type(&entry.types, Type::Struct(ext_base_struct));
    entry.types = entry_types;
    let HirItemKind::Function(entry_fn) = &mut entry.hir.items[0].kind else {
        panic!("entry fn");
    };
    let body = entry_fn.body.as_mut().expect("entry body");
    body.statements.push(HirStatement {
        id: HirId(30),
        kind: HirStatementKind::Expr(HirExpression {
            id: HirId(31),
            kind: HirExpressionKind::Call(
                Box::new(HirExpression {
                    id: HirId(32),
                    kind: HirExpressionKind::Path(ext_left_fn),
                    ty: None,
                    span: Span::new(35, 40),
                }),
                Vec::new(),
                Vec::new(),
                Some(ext_left_fn),
            ),
            ty: None,
            span: Span::new(35, 42),
        }),
        span: Span::new(35, 43),
    });
    body.statements.push(HirStatement {
        id: HirId(33),
        kind: HirStatementKind::Expr(HirExpression {
            id: HirId(34),
            kind: HirExpressionKind::Call(
                Box::new(HirExpression {
                    id: HirId(35),
                    kind: HirExpressionKind::Path(ext_right_fn),
                    ty: None,
                    span: Span::new(44, 49),
                }),
                Vec::new(),
                Vec::new(),
                Some(ext_right_fn),
            ),
            ty: None,
            span: Span::new(44, 51),
        }),
        span: Span::new(44, 52),
    });

    let package = EmitterPackage {
        version: 1,
        manifest: None,
        entry: Some("src/entry.fab".to_owned()),
        device: None,
        test_focus: None,
        modules: vec![
            EmitterModule {
                source: "src/entry.fab".to_owned(),
                segments: vec!["entry".to_owned()],
                document: "module-0.fab".to_owned(),
                imports: vec![
                    EmitterImport {
                        binding: "left".to_owned(),
                        source: "src/left.fab".to_owned(),
                    },
                    EmitterImport {
                        binding: "right".to_owned(),
                        source: "src/right.fab".to_owned(),
                    },
                ],
                providers: Vec::new(),
                module_digest: Some(sha_fill('c')),
                kind: "module".to_owned(),
                owner: None,
                unit_id: None,
            },
            EmitterModule {
                source: "src/left.fab".to_owned(),
                segments: vec!["left".to_owned()],
                document: "module-1.fab".to_owned(),
                imports: vec![EmitterImport {
                    binding: "base".to_owned(),
                    source: "src/base.fab".to_owned(),
                }],
                providers: Vec::new(),
                module_digest: Some(sha_fill('d')),
                kind: "module".to_owned(),
                owner: None,
                unit_id: None,
            },
            EmitterModule {
                source: "src/right.fab".to_owned(),
                segments: vec!["right".to_owned()],
                document: "module-2.fab".to_owned(),
                imports: vec![EmitterImport {
                    binding: "base".to_owned(),
                    source: "src/base.fab".to_owned(),
                }],
                providers: Vec::new(),
                module_digest: Some(sha_fill('e')),
                kind: "module".to_owned(),
                owner: None,
                unit_id: None,
            },
            EmitterModule {
                source: "src/base.fab".to_owned(),
                segments: vec!["base".to_owned()],
                document: "module-3.fab".to_owned(),
                imports: Vec::new(),
                providers: Vec::new(),
                module_digest: Some(sha_fill('f')),
                kind: "module".to_owned(),
                owner: None,
                unit_id: None,
            },
        ],
    };

    let mut base_ref = ExternalDefinitionMap::new();
    base_ref
        .insert(
            ext_base_struct,
            ExternalDefExpectation {
                kind: ExternalDefKind::Struct,
                provider: "base".to_owned(),
                target: "struct:BasePayload".to_owned(),
            },
        )
        .expect("insert base struct");

    let mut entry_ext = base_ref.clone();
    entry_ext
        .insert(
            ext_left_fn,
            ExternalDefExpectation {
                kind: ExternalDefKind::Function,
                provider: "left".to_owned(),
                target: "fn:compute".to_owned(),
            },
        )
        .expect("insert left");
    entry_ext
        .insert(
            ext_right_fn,
            ExternalDefExpectation {
                kind: ExternalDefKind::Function,
                provider: "right".to_owned(),
                target: "fn:compute".to_owned(),
            },
        )
        .expect("insert right");

    let mut external_defs = BTreeMap::new();
    external_defs.insert("src/entry.fab".to_owned(), entry_ext);
    external_defs.insert("src/left.fab".to_owned(), base_ref.clone());
    external_defs.insert("src/right.fab".to_owned(), base_ref);

    PackageFixture {
        package,
        units: vec![entry, left, right, base],
        external_defs,
    }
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

fn pass_caps_json(name: &str, supports_package: bool) -> String {
    let shape = wire_shape_hash();
    format!(
        r#"{{"protocol_version":{PROTOCOL_MAJOR},"role":"pass","name":"{name}","description":"test pkg pass {name}","supports_package":{supports_package},"deterministic":true,"cacheable":true,"input":{{"tier":"hir","schema_version":{HIR_SCHEMA},"shape_hash":"{shape}"}},"output":{{"tier":"hir","schema_version":{HIR_SCHEMA},"shape_hash":"{shape}"}}}}"#,
    )
}

#[cfg(unix)]
fn install_pkg_pass(
    dir: &Path,
    name: &str,
    supports_package: bool,
    transform_body: &str,
    invocation_log: Option<&Path>,
    staging_log: Option<&Path>,
) -> PassProviderIdentity {
    fs::create_dir_all(dir).expect("create pass dir");
    let caps_path = dir.join(format!("{name}.caps.json"));
    fs::write(&caps_path, pass_caps_json(name, supports_package)).expect("write caps");
    let log_stmt = invocation_log.map_or_else(String::new, |log| {
        format!("printf '%s\\n' \"$*\" >> {}\n", shell_quote(log))
    });
    let staging_stmt = staging_log.map_or_else(String::new, |log| {
        format!("printf '%s\\n%s\\n' \"$3\" \"$5\" > {}\n", shell_quote(log))
    });
    let script = format!(
        "#!/bin/sh\ncase \"$1\" in\n  capabilities)\n    cat {}\n    ;;\n  transform)\n    {log_stmt}    {staging_stmt}    {transform_body}\n    ;;\n  *)\n    echo \"unexpected verb: $1\" >&2\n    exit 64\n    ;;\nesac\n",
        shell_quote(&caps_path)
    );
    let exe = write_executable(dir, &format!("faber-pass-{name}"), &script);
    PassProviderIdentity::external(name, exe)
}

#[cfg(unix)]
fn install_stub_emitter(dir: &Path, name: &str) {
    fs::create_dir_all(dir).expect("create emitter dir");
    let caps_path = dir.join(format!("{name}.emitter.caps.json"));
    let caps = format!(
        r#"{{"protocol_version":{PROTOCOL_MAJOR},"target":"{name}","description":"stub {name}","output_extension":"out","supports_package":true,"input_tiers":[{{"tier":"hir","formats":[1]}}]}}"#,
    );
    fs::write(&caps_path, caps).expect("write emitter caps");
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then cat {}; else cat >/dev/null; fi\n",
        shell_quote(&caps_path)
    );
    write_executable(dir, &format!("faber-emit-{name}"), &script);
}

#[cfg(unix)]
fn assert_staging_cleaned_up(staging_log: &Path) {
    let raw = fs::read_to_string(staging_log).expect("staging log should exist");
    let mut lines = raw.lines();
    let input_dir = PathBuf::from(lines.next().expect("recorded input dir"));
    let output_dir = PathBuf::from(lines.next().expect("recorded output dir"));
    let parent_dir = input_dir.parent().expect("staging parent");
    assert!(
        !input_dir.exists(),
        "staging input dir must be removed after return: {}",
        input_dir.display()
    );
    assert!(
        !output_dir.exists(),
        "staging output dir must be removed after return: {}",
        output_dir.display()
    );
    assert!(
        !parent_dir.exists(),
        "staging parent workspace must be removed after return: {}",
        parent_dir.display()
    );
}

fn assert_previous_package_remains_usable(fixture: &PackageFixture) {
    let identity = validate_pass_package_artifacts(
        &fixture.package,
        &fixture.units,
        fixture.package.clone(),
        fixture.units.clone(),
        Some(&fixture.external_defs),
        None,
    )
    .expect("previous accepted package must remain completely usable and unmodified");
    assert_eq!(identity.delta, PackagePassDelta::Identity);
}

#[cfg(unix)]
#[test]
fn pass_package_transport_two_module_single_invocation_propagates_edit_and_cleans_staging() {
    let tmp = TempDir::new("two-module-ok");
    let pass_dir = tmp.path().join("passes");
    let emitter_dir = tmp.path().join("emitters");
    let inv_log = tmp.path().join("invocations.log");
    let staging_log = tmp.path().join("staging.log");
    let input_manifest_capture = tmp.path().join("captured_input_package.json");

    // Pass verifies CLI shape `--package <in> --out-dir <out>`, checks EmitterPackage v1
    // layout (not FHIR bundle), copies module-0 unchanged, and transforms helper module-1
    // return literal 10 -> 42.
    let body = format!(
        r#"if [ "$2" != "--package" ] || [ "$4" != "--out-dir" ]; then
  echo "bad cli args: $*" >&2
  exit 64
fi
IN_DIR="$3"
OUT_DIR="$5"
cp "$IN_DIR/package.json" {}
cp "$IN_DIR/package.json" "$OUT_DIR/package.json"
cp "$IN_DIR/module-0.fab" "$OUT_DIR/module-0.fab"
sed 's/(int 10)/(int 42)/g' "$IN_DIR/module-1.fab" > "$OUT_DIR/module-1.fab"
"#,
        shell_quote(&input_manifest_capture)
    );

    let provider = install_pkg_pass(
        &pass_dir,
        "pkg-helper-fold",
        true,
        &body,
        Some(&inv_log),
        Some(&staging_log),
    );
    install_stub_emitter(&emitter_dir, "stub");

    let fixture = two_module_fixture();
    let orig_main_hash = fixture.units[0].source_identity.content_hash.clone();
    let orig_helper_hash = fixture.units[1].source_identity.content_hash.clone();

    let plan_opts = PassPlanOptions {
        pass_search_dirs: Some(vec![pass_dir]),
        emitter_search_dirs: Some(vec![emitter_dir]),
        probe_limits: ProbeLimits::default(),
        ..PassPlanOptions::default()
    };
    let plan = plan_hir_pass_chain_with(&["pkg-helper-fold"], "stub", true, &plan_opts)
        .expect("package plan succeeds");
    let stage = &plan.stages()[0];
    let resolved = plan.provider(stage).expect("provider exists");
    assert_eq!(resolved.identity.path, provider.path);

    let result = transform_planned_package_stage(
        stage,
        resolved,
        &fixture.package,
        &fixture.units,
        Some(&fixture.external_defs),
        PackageTransformLimits::default(),
    )
    .expect("two-module package pass succeeds");

    // 1. Exactly one invocation for the whole multi-unit package.
    let inv_text = fs::read_to_string(&inv_log).expect("read invocation log");
    let invocations: Vec<&str> = inv_text.lines().collect();
    assert_eq!(
        invocations.len(),
        1,
        "expected exactly 1 invocation: {invocations:?}"
    );
    assert!(invocations[0].starts_with("transform --package "));

    // 2. Staged input package.json used EmitterPackage v1 layout (never FHIR bundle schema_version).
    let captured_json: serde_json::Value = serde_json::from_slice(
        &fs::read(&input_manifest_capture).expect("read captured package.json"),
    )
    .expect("valid staged package.json");
    assert_eq!(captured_json["version"], 1);
    assert!(captured_json.get("schema_version").is_none());
    assert_eq!(captured_json["entry"], "src/main.fab");

    // 3. Helper body change is validated & propagated, while unchanged main keeps original identity/digest.
    assert_eq!(
        result.validated.delta,
        PackagePassDelta::Transformed {
            edited_modules: vec!["src/helper.fab".to_owned()]
        }
    );
    let main_unit = result.validated.unit("src/main.fab").expect("main unit");
    let helper_unit = result
        .validated
        .unit("src/helper.fab")
        .expect("helper unit");
    assert_eq!(main_unit.delta, AdmittedPassDelta::Identity);
    assert_eq!(
        main_unit.artifact.source_identity.relative_path,
        "src/main.fab"
    );
    assert_eq!(
        main_unit.artifact.source_identity.content_hash,
        orig_main_hash
    );
    assert_eq!(
        result.validated.package.modules[0].module_digest.as_deref(),
        Some(sha_fill('a').as_str())
    );

    assert!(matches!(
        helper_unit.delta,
        AdmittedPassDelta::ScalarIntReturnLiteralEdits(_)
    ));
    assert_eq!(first_return_int(&helper_unit.artifact), Some(42));
    assert_eq!(
        helper_unit.artifact.source_identity.relative_path,
        "src/helper.fab"
    );
    assert_ne!(
        helper_unit.artifact.source_identity.content_hash,
        orig_helper_hash
    );
    assert_ne!(
        result.validated.package.modules[1].module_digest.as_deref(),
        Some(sha_fill('b').as_str())
    );

    // 4. Staging directory is cleaned up and original fixture remains untouched.
    assert_staging_cleaned_up(&staging_log);
    assert_eq!(first_return_int(&fixture.units[1]), Some(10));
    assert_previous_package_remains_usable(&fixture);
}

#[cfg(unix)]
#[test]
fn pass_package_transport_diamond_graph_single_invocation_and_attributable_sources() {
    let tmp = TempDir::new("diamond-ok");
    let pass_dir = tmp.path().join("passes");
    let inv_log = tmp.path().join("invocations.log");
    let staging_log = tmp.path().join("staging.log");

    // Transform only `src/base.fab` (module-3.fab: 5 -> 77) while leaving entry/left/right unchanged.
    let body = r#"IN_DIR="$3"
OUT_DIR="$5"
cp "$IN_DIR/package.json" "$OUT_DIR/package.json"
cp "$IN_DIR/module-0.fab" "$OUT_DIR/module-0.fab"
cp "$IN_DIR/module-1.fab" "$OUT_DIR/module-1.fab"
cp "$IN_DIR/module-2.fab" "$OUT_DIR/module-2.fab"
sed 's/(int 5)/(int 77)/g' "$IN_DIR/module-3.fab" > "$OUT_DIR/module-3.fab"
"#;

    let provider = install_pkg_pass(
        &pass_dir,
        "diamond-fold",
        true,
        body,
        Some(&inv_log),
        Some(&staging_log),
    );
    let fixture = four_module_diamond_fixture();

    let result = transform_hir_package(
        0,
        "diamond-fold",
        &provider,
        &fixture.package,
        &fixture.units,
        Some(&fixture.external_defs),
        PackageTransformLimits::default(),
    )
    .expect("diamond package pass succeeds");

    let inv_text = fs::read_to_string(&inv_log).expect("read invocation log");
    assert_eq!(inv_text.lines().count(), 1, "diamond must invoke pass once");

    assert_eq!(
        result.validated.delta,
        PackagePassDelta::Transformed {
            edited_modules: vec!["src/base.fab".to_owned()]
        }
    );
    for unchanged_id in ["src/entry.fab", "src/left.fab", "src/right.fab"] {
        let unit = result.validated.unit(unchanged_id).expect("unchanged unit");
        assert_eq!(unit.delta, AdmittedPassDelta::Identity);
        assert_eq!(unit.artifact.source_identity.relative_path, unchanged_id);
    }
    let base = result.validated.unit("src/base.fab").expect("base unit");
    assert_eq!(first_return_int(&base.artifact), Some(77));
    assert_eq!(base.artifact.source_identity.relative_path, "src/base.fab");

    assert_staging_cleaned_up(&staging_log);
    assert_previous_package_remains_usable(&fixture);
}

#[cfg(unix)]
#[test]
fn pass_package_transport_rejects_incomplete_writes() {
    let tmp = TempDir::new("incomplete");
    let pass_dir = tmp.path().join("passes");
    let fixture = two_module_fixture();

    // 1. Missing package.json (empty output directory).
    let log_empty = tmp.path().join("staging_empty.log");
    let empty_pass = install_pkg_pass(&pass_dir, "empty-out", true, "true", None, Some(&log_empty));
    let err = transform_hir_package(
        0,
        "empty-out",
        &empty_pass,
        &fixture.package,
        &fixture.units,
        Some(&fixture.external_defs),
        PackageTransformLimits::default(),
    )
    .expect_err("missing package.json must fail");
    assert_eq!(err.kind, PassPackageTransportErrorKind::InvalidOutputLayout);
    assert!(err.to_string().contains("package.json"));
    assert_staging_cleaned_up(&log_empty);
    assert_previous_package_remains_usable(&fixture);

    // 2. package.json present, but module-1.fab missing.
    let log_missing_mod = tmp.path().join("staging_missing_mod.log");
    let missing_mod_pass = install_pkg_pass(
        &pass_dir,
        "missing-mod",
        true,
        "cp \"$3/package.json\" \"$5/package.json\"\ncp \"$3/module-0.fab\" \"$5/module-0.fab\"\n",
        None,
        Some(&log_missing_mod),
    );
    let err = transform_hir_package(
        1,
        "missing-mod",
        &missing_mod_pass,
        &fixture.package,
        &fixture.units,
        Some(&fixture.external_defs),
        PackageTransformLimits::default(),
    )
    .expect_err("missing module document must fail");
    assert_eq!(err.kind, PassPackageTransportErrorKind::InvalidOutputLayout);
    assert!(err.to_string().contains("module-1.fab"));
    assert_staging_cleaned_up(&log_missing_mod);
    assert_previous_package_remains_usable(&fixture);
}

#[cfg(unix)]
#[test]
fn pass_package_transport_rejects_unexpected_extra_files_and_subdirs() {
    let tmp = TempDir::new("extra-files");
    let pass_dir = tmp.path().join("passes");
    let fixture = two_module_fixture();

    // 1. Extra file in output dir.
    let log_extra = tmp.path().join("staging_extra.log");
    let extra_pass = install_pkg_pass(
        &pass_dir,
        "extra-file",
        true,
        "cp \"$3/package.json\" \"$5/package.json\"\ncp \"$3/module-0.fab\" \"$5/module-0.fab\"\ncp \"$3/module-1.fab\" \"$5/module-1.fab\"\ntouch \"$5/stray.txt\"\n",
        None,
        Some(&log_extra),
    );
    let err = transform_hir_package(
        0,
        "extra-file",
        &extra_pass,
        &fixture.package,
        &fixture.units,
        Some(&fixture.external_defs),
        PackageTransformLimits::default(),
    )
    .expect_err("unexpected extra file must fail");
    assert_eq!(err.kind, PassPackageTransportErrorKind::InvalidOutputLayout);
    assert!(err.to_string().contains("stray.txt"));
    assert_staging_cleaned_up(&log_extra);
    assert_previous_package_remains_usable(&fixture);

    // 2. Unexpected empty subdirectory in output dir.
    let log_subdir = tmp.path().join("staging_subdir.log");
    let subdir_pass = install_pkg_pass(
        &pass_dir,
        "extra-dir",
        true,
        "cp \"$3/package.json\" \"$5/package.json\"\ncp \"$3/module-0.fab\" \"$5/module-0.fab\"\ncp \"$3/module-1.fab\" \"$5/module-1.fab\"\nmkdir \"$5/extra_dir\"\n",
        None,
        Some(&log_subdir),
    );
    let err = transform_hir_package(
        0,
        "extra-dir",
        &subdir_pass,
        &fixture.package,
        &fixture.units,
        Some(&fixture.external_defs),
        PackageTransformLimits::default(),
    )
    .expect_err("unexpected subdirectory must fail");
    assert_eq!(err.kind, PassPackageTransportErrorKind::InvalidOutputLayout);
    assert!(err.to_string().contains("extra_dir"));
    assert_staging_cleaned_up(&log_subdir);
    assert_previous_package_remains_usable(&fixture);
}

#[cfg(unix)]
#[test]
fn pass_package_transport_rejects_out_of_root_paths_and_symlink_escapes() {
    let tmp = TempDir::new("escape");
    let pass_dir = tmp.path().join("passes");
    let fixture = two_module_fixture();

    let outside_doc = tmp.path().join("outside.fab");
    let doc0 = encode_hir_unit_document(None, &fixture.units[0]).expect("encode doc0");
    fs::write(&outside_doc, &doc0).expect("write outside doc");

    let outside_dir = tmp.path().join("outside_dir");
    fs::create_dir_all(&outside_dir).expect("create outside dir");
    fs::write(outside_dir.join("module-0.fab"), &doc0).expect("write outside dir doc");

    // 1. Out-of-root document path (`../escape.hir`).
    let log_dotdot = tmp.path().join("staging_dotdot.log");
    let dotdot_pass = install_pkg_pass(
        &pass_dir,
        "dotdot-escape",
        true,
        "sed 's/\"module-0.fab\"/\"..\\/escape.hir\"/' \"$3/package.json\" > \"$5/package.json\"\ncp \"$3/module-1.fab\" \"$5/module-1.fab\"\n",
        None,
        Some(&log_dotdot),
    );
    let err = transform_hir_package(
        0,
        "dotdot-escape",
        &dotdot_pass,
        &fixture.package,
        &fixture.units,
        Some(&fixture.external_defs),
        PackageTransformLimits::default(),
    )
    .expect_err("out-of-root ../escape.hir must fail");
    assert_eq!(err.kind, PassPackageTransportErrorKind::InvalidOutputLayout);
    assert!(err.to_string().contains("../escape.hir"));
    assert_staging_cleaned_up(&log_dotdot);
    assert_previous_package_remains_usable(&fixture);

    // 2. Symlink module document pointing outside `<output-dir>`.
    let log_sym_file = tmp.path().join("staging_sym_file.log");
    let sym_file_pass = install_pkg_pass(
        &pass_dir,
        "sym-file",
        true,
        &format!(
            "cp \"$3/package.json\" \"$5/package.json\"\nln -s {} \"$5/module-0.fab\"\ncp \"$3/module-1.fab\" \"$5/module-1.fab\"\n",
            shell_quote(&outside_doc)
        ),
        None,
        Some(&log_sym_file),
    );
    let err = transform_hir_package(
        0,
        "sym-file",
        &sym_file_pass,
        &fixture.package,
        &fixture.units,
        Some(&fixture.external_defs),
        PackageTransformLimits::default(),
    )
    .expect_err("symlink module document must fail");
    assert_eq!(err.kind, PassPackageTransportErrorKind::InvalidOutputLayout);
    assert!(err.to_string().contains("symlink"));
    assert_staging_cleaned_up(&log_sym_file);
    assert_previous_package_remains_usable(&fixture);

    // 3. Symlink intermediate directory pointing outside `<output-dir>`.
    let log_sym_dir = tmp.path().join("staging_sym_dir.log");
    let sym_dir_pass = install_pkg_pass(
        &pass_dir,
        "sym-dir",
        true,
        &format!(
            "sed 's/\"module-0.fab\"/\"sub\\/module-0.fab\"/' \"$3/package.json\" > \"$5/package.json\"\nln -s {} \"$5/sub\"\ncp \"$3/module-1.fab\" \"$5/module-1.fab\"\n",
            shell_quote(&outside_dir)
        ),
        None,
        Some(&log_sym_dir),
    );
    let err = transform_hir_package(
        0,
        "sym-dir",
        &sym_dir_pass,
        &fixture.package,
        &fixture.units,
        Some(&fixture.external_defs),
        PackageTransformLimits::default(),
    )
    .expect_err("symlink intermediate dir must fail");
    assert_eq!(err.kind, PassPackageTransportErrorKind::InvalidOutputLayout);
    assert!(err.to_string().contains("symlink"));
    assert_staging_cleaned_up(&log_sym_dir);
    assert_previous_package_remains_usable(&fixture);

    // 4. Symlink package.json pointing outside `<output-dir>`.
    let outside_manifest = tmp.path().join("outside_package.json");
    fs::write(&outside_manifest, "{}").expect("write outside manifest");
    let log_sym_manifest = tmp.path().join("staging_sym_manifest.log");
    let sym_manifest_pass = install_pkg_pass(
        &pass_dir,
        "sym-manifest",
        true,
        &format!(
            "ln -s {} \"$5/package.json\"\ncp \"$3/module-0.fab\" \"$5/module-0.fab\"\ncp \"$3/module-1.fab\" \"$5/module-1.fab\"\n",
            shell_quote(&outside_manifest)
        ),
        None,
        Some(&log_sym_manifest),
    );
    let err = transform_hir_package(
        0,
        "sym-manifest",
        &sym_manifest_pass,
        &fixture.package,
        &fixture.units,
        Some(&fixture.external_defs),
        PackageTransformLimits::default(),
    )
    .expect_err("symlink package.json must fail");
    assert_eq!(err.kind, PassPackageTransportErrorKind::InvalidOutputLayout);
    assert!(err.to_string().contains("symlink"));
    assert_staging_cleaned_up(&log_sym_manifest);
    assert_previous_package_remains_usable(&fixture);
}

#[cfg(unix)]
#[test]
fn pass_package_transport_rejects_duplicate_module_identities() {
    let tmp = TempDir::new("duplicate-id");
    let pass_dir = tmp.path().join("passes");
    let staging_log = tmp.path().join("staging.log");
    let fixture = two_module_fixture();

    // Rewrite module-1's `source` from `src/helper.fab` to `src/main.fab` (duplicate identity).
    let body = r#"sed 's/"segments":\["helper"\],"source":"src\/helper.fab"/"segments":["helper"],"source":"src\/main.fab"/' "$3/package.json" > "$5/package.json"
cp "$3/module-0.fab" "$5/module-0.fab"
cp "$3/module-1.fab" "$5/module-1.fab"
"#;
    let dup_pass = install_pkg_pass(&pass_dir, "dup-id", true, body, None, Some(&staging_log));

    let err = transform_hir_package(
        0,
        "dup-id",
        &dup_pass,
        &fixture.package,
        &fixture.units,
        Some(&fixture.external_defs),
        PackageTransformLimits::default(),
    )
    .expect_err("duplicate module identities must fail");

    assert_eq!(err.kind, PassPackageTransportErrorKind::ValidationRejected);
    let pkg_err = err.package_error.as_ref().expect("D1 package error");
    assert_eq!(pkg_err.kind, PassPackageErrorKind::DuplicateUnit);
    assert_staging_cleaned_up(&staging_log);
    assert_previous_package_remains_usable(&fixture);
}

#[cfg(unix)]
#[test]
fn pass_package_transport_rejects_input_directory_clobber() {
    let tmp = TempDir::new("input-clobber");
    let pass_dir = tmp.path().join("passes");
    let fixture = two_module_fixture();

    // 1. Pass mutates a file inside `<input-dir>` while producing valid output.
    let log_mutate = tmp.path().join("staging_mutate.log");
    let mutating_pass = install_pkg_pass(
        &pass_dir,
        "mutate-input",
        true,
        "cp \"$3/package.json\" \"$5/package.json\"\ncp \"$3/module-0.fab\" \"$5/module-0.fab\"\ncp \"$3/module-1.fab\" \"$5/module-1.fab\"\nprintf ' ' >> \"$3/module-1.fab\"\n",
        None,
        Some(&log_mutate),
    );
    let err = transform_hir_package(
        0,
        "mutate-input",
        &mutating_pass,
        &fixture.package,
        &fixture.units,
        Some(&fixture.external_defs),
        PackageTransformLimits::default(),
    )
    .expect_err("mutating input dir must be rejected");
    assert_eq!(err.kind, PassPackageTransportErrorKind::InputClobbered);
    assert_staging_cleaned_up(&log_mutate);
    assert_previous_package_remains_usable(&fixture);

    // 2. Pass adds an extra file inside `<input-dir>`.
    let log_add = tmp.path().join("staging_add.log");
    let adding_pass = install_pkg_pass(
        &pass_dir,
        "add-input",
        true,
        "cp \"$3/package.json\" \"$5/package.json\"\ncp \"$3/module-0.fab\" \"$5/module-0.fab\"\ncp \"$3/module-1.fab\" \"$5/module-1.fab\"\ntouch \"$3/rogue.txt\"\n",
        None,
        Some(&log_add),
    );
    let err = transform_hir_package(
        0,
        "add-input",
        &adding_pass,
        &fixture.package,
        &fixture.units,
        Some(&fixture.external_defs),
        PackageTransformLimits::default(),
    )
    .expect_err("adding file to input dir must be rejected");
    assert_eq!(err.kind, PassPackageTransportErrorKind::InputClobbered);
    assert_staging_cleaned_up(&log_add);
    assert_previous_package_remains_usable(&fixture);
}

#[cfg(unix)]
#[test]
fn pass_package_transport_rejects_nonzero_exit_after_valid_output_and_structured_refusal() {
    let tmp = TempDir::new("exit-and-refusal");
    let pass_dir = tmp.path().join("passes");
    let fixture = two_module_fixture();

    // 1. Nonzero exit AFTER writing completely valid output package.
    let log_nonzero = tmp.path().join("staging_nonzero.log");
    let nonzero_pass = install_pkg_pass(
        &pass_dir,
        "nonzero-valid-out",
        true,
        "cp \"$3/package.json\" \"$5/package.json\"\ncp \"$3/module-0.fab\" \"$5/module-0.fab\"\ncp \"$3/module-1.fab\" \"$5/module-1.fab\"\necho 'late failure' >&2\nexit 65\n",
        None,
        Some(&log_nonzero),
    );
    let err = transform_hir_package(
        2,
        "nonzero-valid-out",
        &nonzero_pass,
        &fixture.package,
        &fixture.units,
        Some(&fixture.external_defs),
        PackageTransformLimits::default(),
    )
    .expect_err("nonzero exit after valid output must fail");
    assert_eq!(err.kind, PassPackageTransportErrorKind::ExecutionFailed);
    assert_eq!(err.status, exit_status::DATA_ERROR);
    assert!(err.to_string().contains("pass #3"));
    assert!(err.to_string().contains("late failure"));
    assert_staging_cleaned_up(&log_nonzero);
    assert_previous_package_remains_usable(&fixture);

    // 2. Structured refusal on stderr (even with exit 0 and valid output).
    let log_refusal = tmp.path().join("staging_refusal.log");
    let refusal_pass = install_pkg_pass(
        &pass_dir,
        "refuser",
        true,
        r#"cp "$3/package.json" "$5/package.json"
cp "$3/module-0.fab" "$5/module-0.fab"
cp "$3/module-1.fab" "$5/module-1.fab"
printf '{"kind":"refusal","category":"unsupported","target":"refuser","issue":"pkg_refused","message":"package pass refused input graph"}\n' >&2
exit 65
"#,
        None,
        Some(&log_refusal),
    );
    let err = transform_hir_package(
        1,
        "refuser",
        &refusal_pass,
        &fixture.package,
        &fixture.units,
        Some(&fixture.external_defs),
        PackageTransformLimits::default(),
    )
    .expect_err("structured refusal must fail");
    assert_eq!(err.kind, PassPackageTransportErrorKind::Refusal);
    assert_eq!(err.refusals.len(), 1);
    assert_eq!(err.refusals[0].category, "unsupported");
    assert_eq!(err.refusals[0].message, "package pass refused input graph");
    let stage_failure = err.into_stage_failure();
    assert_eq!(stage_failure.stage_index, 1);
    assert_eq!(
        stage_failure.kind,
        faber_cli::emitter_protocol::PassStageFailureKind::Refusal
    );
    assert_staging_cleaned_up(&log_refusal);
    assert_previous_package_remains_usable(&fixture);
}

#[cfg(unix)]
#[test]
fn pass_package_transport_rejects_mismatched_external_references_and_framing_and_timeout() {
    let tmp = TempDir::new("extref-framing-timeout");
    let pass_dir = tmp.path().join("passes");
    let fixture = two_module_fixture();

    // 1. Mismatched provider ownership & mismatched external references caught by D1 validation:
    //    (a) Pass mutates `providers` metadata in `package.json` (`norma` -> `forged_provider`).
    let log_prov = tmp.path().join("staging_prov.log");
    let mut_prov_pass = install_pkg_pass(
        &pass_dir,
        "mut-provider",
        true,
        "sed 's/\"provider\":\"norma\"/\"provider\":\"forged_provider\"/' \"$3/package.json\" > \"$5/package.json\"\ncp \"$3/module-0.fab\" \"$5/module-0.fab\"\ncp \"$3/module-1.fab\" \"$5/module-1.fab\"\n",
        None,
        Some(&log_prov),
    );
    let err = transform_hir_package(
        0,
        "mut-provider",
        &mut_prov_pass,
        &fixture.package,
        &fixture.units,
        Some(&fixture.external_defs),
        PackageTransformLimits::default(),
    )
    .expect_err("mutated provider ownership must fail D1 validation");
    assert_eq!(err.kind, PassPackageTransportErrorKind::ValidationRejected);
    let pkg_err = err.package_error.as_ref().expect("D1 package error");
    assert_eq!(pkg_err.kind, PassPackageErrorKind::MutatedProviderOwnership);
    assert_staging_cleaned_up(&log_prov);
    assert_previous_package_remains_usable(&fixture);

    //    (b) Mismatched external reference (`src/main.fab` expects `struct:Phantom` in `src/helper.fab`).
    let log_extref = tmp.path().join("staging_extref.log");
    let echo_pass = install_pkg_pass(
        &pass_dir,
        "extref-echo",
        true,
        "cp \"$3/package.json\" \"$5/package.json\"\ncp \"$3/module-0.fab\" \"$5/module-0.fab\"\ncp \"$3/module-1.fab\" \"$5/module-1.fab\"\n",
        None,
        Some(&log_extref),
    );
    let mut bad_ext_defs = fixture.external_defs.clone();
    let mut forged_main_ext = ExternalDefinitionMap::new();
    forged_main_ext
        .insert(
            DefId(USER_DEF_ID_BASE + 500),
            ExternalDefExpectation {
                kind: ExternalDefKind::Struct,
                provider: "src/helper.fab".to_owned(),
                target: "struct:Phantom".to_owned(),
            },
        )
        .expect("insert forged external ref");
    bad_ext_defs.insert("src/main.fab".to_owned(), forged_main_ext);
    let err = transform_hir_package(
        0,
        "extref-echo",
        &echo_pass,
        &fixture.package,
        &fixture.units,
        Some(&bad_ext_defs),
        PackageTransformLimits::default(),
    )
    .expect_err("mismatched external reference must fail D1 validation");
    assert_eq!(err.kind, PassPackageTransportErrorKind::ValidationRejected);
    let pkg_err = err.package_error.as_ref().expect("D1 package error");
    assert_eq!(
        pkg_err.kind,
        PassPackageErrorKind::ExternalReferenceViolation
    );
    assert_staging_cleaned_up(&log_extref);
    assert_previous_package_remains_usable(&fixture);

    // 2. Invalid HIR framing (extra `+++ sexp mir` section in output document).
    let log_framing = tmp.path().join("staging_framing.log");
    let bad_framing_pass = install_pkg_pass(
        &pass_dir,
        "bad-framing",
        true,
        "cp \"$3/package.json\" \"$5/package.json\"\ncp \"$3/module-0.fab\" \"$5/module-0.fab\"\ncp \"$3/module-1.fab\" \"$5/module-1.fab\"\nprintf '\\n+++ sexp mir\\n(mir)\\n' >> \"$5/module-1.fab\"\n",
        None,
        Some(&log_framing),
    );
    let err = transform_hir_package(
        0,
        "bad-framing",
        &bad_framing_pass,
        &fixture.package,
        &fixture.units,
        Some(&fixture.external_defs),
        PackageTransformLimits::default(),
    )
    .expect_err("extra +++ sexp mir section must fail");
    assert_eq!(err.kind, PassPackageTransportErrorKind::InvalidOutputLayout);
    assert_staging_cleaned_up(&log_framing);
    assert_previous_package_remains_usable(&fixture);

    // 3. Timeout kills child and cleans up staging dir.
    let log_timeout = tmp.path().join("staging_timeout.log");
    let slow_pass = install_pkg_pass(
        &pass_dir,
        "slow-pkg",
        true,
        "exec sleep 10",
        None,
        Some(&log_timeout),
    );
    let limits = PackageTransformLimits {
        process: TransformLimits {
            timeout: Duration::from_millis(60),
            ..TransformLimits::default()
        },
        ..PackageTransformLimits::default()
    };
    let err = transform_hir_package(
        0,
        "slow-pkg",
        &slow_pass,
        &fixture.package,
        &fixture.units,
        Some(&fixture.external_defs),
        limits,
    )
    .expect_err("slow package pass must time out");
    assert_eq!(err.kind, PassPackageTransportErrorKind::Timeout);
    assert_eq!(err.status, exit_status::UNAVAILABLE);
    assert_staging_cleaned_up(&log_timeout);
    assert_previous_package_remains_usable(&fixture);
}

#[cfg(unix)]
#[test]
fn pass_package_transport_rejects_windows_drive_and_malformed_refusal_and_unsupported_capability() {
    let tmp = TempDir::new("drive-malformed-cap");
    let pass_dir = tmp.path().join("passes");
    let emitter_dir = tmp.path().join("emitters");
    let fixture = two_module_fixture();

    // 1. Windows drive prefix document path (`C:\escape.hir`).
    let log_drive = tmp.path().join("staging_drive.log");
    let drive_pass = install_pkg_pass(
        &pass_dir,
        "drive-escape",
        true,
        "sed 's/\"module-0.fab\"/\"C:\\\\\\\\escape.hir\"/' \"$3/package.json\" > \"$5/package.json\"\ncp \"$3/module-1.fab\" \"$5/module-1.fab\"\n",
        None,
        Some(&log_drive),
    );
    let err = transform_hir_package(
        0,
        "drive-escape",
        &drive_pass,
        &fixture.package,
        &fixture.units,
        Some(&fixture.external_defs),
        PackageTransformLimits::default(),
    )
    .expect_err("Windows drive path must fail");
    assert_eq!(err.kind, PassPackageTransportErrorKind::InvalidOutputLayout);
    assert_staging_cleaned_up(&log_drive);
    assert_previous_package_remains_usable(&fixture);

    // 2. Malformed refusal JSON on stderr even on exit 0 with valid output.
    let log_malformed = tmp.path().join("staging_malformed_refusal.log");
    let malformed_refusal_pass = install_pkg_pass(
        &pass_dir,
        "malformed-refusal",
        true,
        "cp \"$3/package.json\" \"$5/package.json\"\ncp \"$3/module-0.fab\" \"$5/module-0.fab\"\ncp \"$3/module-1.fab\" \"$5/module-1.fab\"\nprintf '{\"kind\":\"refusal\",\"category\":123,\"message\":null}\\n' >&2\nexit 0\n",
        None,
        Some(&log_malformed),
    );
    let err = transform_hir_package(
        0,
        "malformed-refusal",
        &malformed_refusal_pass,
        &fixture.package,
        &fixture.units,
        Some(&fixture.external_defs),
        PackageTransformLimits::default(),
    )
    .expect_err("malformed refusal JSON must fail");
    assert_eq!(err.kind, PassPackageTransportErrorKind::ExecutionFailed);
    assert_staging_cleaned_up(&log_malformed);
    assert_previous_package_remains_usable(&fixture);

    // 3. `transform_planned_package_stage` rejects unit-only pass (`supports_package=false`).
    let unit_only = install_pkg_pass(&pass_dir, "unit-only", false, "true", None, None);
    install_stub_emitter(&emitter_dir, "stub");
    let unit_plan_opts = PassPlanOptions {
        pass_search_dirs: Some(vec![pass_dir]),
        emitter_search_dirs: Some(vec![emitter_dir]),
        probe_limits: ProbeLimits::default(),
        ..PassPlanOptions::default()
    };
    let unit_plan = plan_hir_pass_chain_with(&["unit-only"], "stub", false, &unit_plan_opts)
        .expect("unit plan succeeds");
    let stage = &unit_plan.stages()[0];
    let resolved = unit_plan.provider(stage).expect("provider exists");
    assert_eq!(resolved.identity.path, unit_only.path);
    let err = transform_planned_package_stage(
        stage,
        resolved,
        &fixture.package,
        &fixture.units,
        Some(&fixture.external_defs),
        PackageTransformLimits::default(),
    )
    .expect_err("supports_package=false must fail");
    assert_eq!(err.kind, PassPackageTransportErrorKind::InvalidInput);
    assert_eq!(err.status, exit_status::UNAVAILABLE);
}
