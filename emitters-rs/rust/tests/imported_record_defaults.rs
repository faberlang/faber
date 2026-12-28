//! Integration tests verifying that `emitters-rs/rust` materializes omitted
//! defaulted fields on imported record/struct construction across both
//! `emit_loaded_unit` (provider imports) and `emit_emitter_package`
//! (multi-module packages), even when `StructFieldSnapshot.init` is `None`.

use faber_emit_rust::{EmitOptions, emit_emitter_package, emit_loaded_unit, emit_rust_document};
use radix_diagnostics::Span;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirField, HirId, HirImport, HirImportItem,
    HirItem, HirItemKind, HirLiteral, HirModule, HirPresentation, HirStatement, HirStatementKind,
    HirStruct, LibraryRegistry,
};
use radix_hir_fhir::artifact::{
    DisplayTokensWire, FileExportSnapshot, FileInterfaceSnapshot, FunctionFactTableWire,
    FunctionProvenanceTableWire, InterfaceLibraryIdentityWire, KernelEligibilityWire,
    KernelRequirementsWire, ResolverSnapshot, SourceIdentity, StructFieldSnapshot,
};
use radix_hir_fhir::emitter_package::{EmitterImport, EmitterModule, EmitterPackage};
use radix_hir_fhir::loaded::{
    LoadedProvider, LoadedProviderEntry, LoadedUnit, ProviderMetadata, UnitMetadata,
};
use radix_lexer::Interner;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_syntax::{MemberVisibility, Visibility};
use radix_types::{Primitive, Type, TypeTable};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

fn find_faber_bin() -> Option<PathBuf> {
    if let Ok(path) = std::env::var("FABER") {
        let p = PathBuf::from(path);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let p = PathBuf::from(home).join(".faber/bin/faber");
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn emit_hir_with_library_home(input: &Path, cwd: &Path) -> Option<String> {
    let faber = find_faber_bin()?;
    let library_home = repo_root().join("native");
    let output = Command::new(faber)
        .args(["emit", "--target", "hir", "--library-home"])
        .arg(&library_home)
        .arg(input)
        .current_dir(cwd)
        .output()
        .expect("run faber emit --target hir");
    assert!(
        output.status.success(),
        "faber emit --target hir failed for {}:\n{}",
        input.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    Some(String::from_utf8(output.stdout).expect("UTF-8 HIR output"))
}

fn shared_runner_target_dir() -> &'static Path {
    static DIR: OnceLock<tempfile::TempDir> = OnceLock::new();
    DIR.get_or_init(|| tempfile::tempdir().expect("shared cargo target tempdir"))
        .path()
}

fn compile_and_run_generated_rust(code: &str, name: &str) -> String {
    let dir = tempfile::tempdir().expect("compile tempdir");
    if !code.contains("faber::") {
        let src = dir.path().join("main.rs");
        let exe = dir.path().join(name);
        std::fs::write(&src, code).expect("write main.rs");
        let compile = Command::new("rustc")
            .args(["--edition", "2024", "-o"])
            .arg(&exe)
            .arg(&src)
            .output()
            .expect("run rustc");
        assert!(
            compile.status.success(),
            "rustc failed for {name}:\n{}\n--- code ---\n{code}",
            String::from_utf8_lossy(&compile.stderr)
        );
        let run = Command::new(&exe).output().expect("run compiled binary");
        assert!(
            run.status.success(),
            "binary {name} failed ({}):\n{}",
            run.status,
            String::from_utf8_lossy(&run.stderr)
        );
        return String::from_utf8(run.stdout).expect("UTF-8 stdout");
    }

    let runtime_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("runtime/rust");
    let src_dir = dir.path().join("src");
    std::fs::create_dir_all(&src_dir).expect("create src dir");
    std::fs::write(src_dir.join("main.rs"), code).expect("write src/main.rs");
    let needs_regex = code.contains("faber::regex") || code.contains("faber::Regex");
    let features = if needs_regex {
        "[\"leaf\", \"regex\"]"
    } else {
        "[\"leaf\"]"
    };
    let manifest = format!(
        "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[workspace]\n\n[dependencies]\nfaber = {{ package = \"faber-rt-rust\", path = {:?}, default-features = false, features = {features} }}\n",
        runtime_dir.to_string_lossy()
    );
    std::fs::write(dir.path().join("Cargo.toml"), manifest).expect("write Cargo.toml");
    let lock_src = repo_root().join("Cargo.lock");
    if lock_src.is_file() {
        let _ = std::fs::copy(&lock_src, dir.path().join("Cargo.lock"));
    }

    let output = Command::new("cargo")
        .args(["run", "--offline", "--quiet", "--manifest-path"])
        .arg(dir.path().join("Cargo.toml"))
        .arg("--target-dir")
        .arg(shared_runner_target_dir())
        .env_remove("CARGO_TARGET_DIR")
        .output()
        .expect("run cargo on generated Rust");
    let code_tail: String = code
        .lines()
        .rev()
        .take(80)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        output.status.success(),
        "cargo run failed for {name}:\nstderr: {}\nstdout: {}\n--- code tail ---\n{code_tail}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8(output.stdout).expect("UTF-8 stdout")
}

fn clear_snapshot_field_inits(unit: &mut LoadedUnit) {
    for (_, iface) in &mut unit.artifact.resolver.file_interfaces {
        for (_, export) in &mut iface.exports {
            if let FileExportSnapshot::Struct { fields, .. } = export {
                for field in fields {
                    field.init = None;
                }
            }
        }
    }
}

fn span() -> Span {
    Span::default()
}

fn empty_resolver() -> ResolverSnapshot {
    ResolverSnapshot {
        namespace_exports: Vec::new(),
        file_interfaces: Vec::new(),
        used_namespaces: Vec::new(),
        imported_nominal_types: Vec::new(),
        ambiguous_imported_nominal_types: Vec::new(),
        conversion_rows: Vec::new(),
        module_bindings: Vec::new(),
        selective_shader_contract_roles: Vec::new(),
    }
}

fn make_loaded_unit(
    hir: HirModule,
    resolver: ResolverSnapshot,
    interner: Interner,
    types: TypeTable,
    provider_units: BTreeMap<String, LoadedProviderEntry>,
) -> LoadedUnit {
    LoadedUnit {
        artifact: UnitMetadata {
            schema_version: radix_hir_fhir::artifact::SCHEMA_VERSION,
            shape_hash: radix_hir_fhir::wire_shape_hash(),
            source_identity: SourceIdentity {
                content_hash: "0".repeat(64),
                relative_path: "main.fab".to_owned(),
            },
            hir,
            presentation: HirPresentation::empty(),
            local_constant_facts: Vec::new(),
            cli_program: None,
            radix_lanes: Vec::new(),
            resolver,
            libraries: LibraryRegistry::default(),
            function_facts: FunctionFactTableWire {
                entries: Vec::new(),
                entry: None,
            },
            callable_discipline: Vec::new(),
            resolved_uses: Vec::new(),
            analysis_stamp: 0,
            gpu_builtins: Vec::new(),
            capability_provenance: FunctionProvenanceTableWire {
                functions: Vec::new(),
            },
            kernel_requirements: KernelRequirementsWire {
                kernels: Vec::new(),
            },
            kernel_eligibility: KernelEligibilityWire {
                functions: Vec::new(),
            },
            display_tokens: DisplayTokensWire {
                true_: "true".to_owned(),
                false_: "false".to_owned(),
                none: "none".to_owned(),
                tuple: "tuple".to_owned(),
            },
            conversation_constructor: None,
            discard_binding_exprs: Vec::new(),
            deprecations: radix_hir::HirDeprecationTable::default(),
        },
        types,
        interner,
        tensor_edge_policies: radix_hir::TensorEdgePolicyTable::default(),
        shape_obligations: radix_hir::shape_obligations::ShapeObligationTable::default(),
        provider_units,
        failable_facts: radix_hir::FailableFacts::default(),
        cli_program: None,
        display_tokens: DisplayTokens {
            true_: "true".to_owned(),
            false_: "false".to_owned(),
            none: "none".to_owned(),
            tuple: "tuple".to_owned(),
        },
    }
}

#[test]
fn norma_sexp_tree_isa_legalized_func_and_http_response_materialize_omitted_defaults() {
    let Some(_) = find_faber_bin() else {
        return;
    };
    let dir = tempfile::tempdir().expect("tempdir");

    let legalize_probe = dir.path().join("legalized_func.fab");
    std::fs::write(
        &legalize_probe,
        r#"+++ toml
locale = "en"

+++ faber
import from "norma:isa/ir"
import from "norma:isa/legalize"

fn make_empty_ir_func() → ir.Func {
    return ir.Func {
        id ← 0,
        name ← "probe",
        revision ← 1,
        params ← empty,
        rets ← empty,
        entry_block ← 0,
        blocks ← empty
    }
}

main {
    let legalize.LegalizedFunc omitted_sig ← legalize.LegalizedFunc {
        func ← make_empty_ir_func(),
        target_id ← "x86_64",
        source_revision ← 1,
        decisions ← empty,
        requirements ← empty,
        refusals ← empty
    }
    let legalize.LegalizedFunc explicit_sig ← legalize.LegalizedFunc {
        func ← make_empty_ir_func(),
        target_id ← "x86_64",
        profile_signature ← "custom_sig",
        source_revision ← 2,
        decisions ← empty,
        requirements ← empty,
        refusals ← empty
    }
    let string joined ← "§|§"(omitted_sig.profile_signature, explicit_sig.profile_signature)
}
"#,
    )
    .expect("write legalized_func probe");
    let legalize_hir = emit_hir_with_library_home(&legalize_probe, dir.path()).expect("hir");
    let legalize_emitted = emit_rust_document(&legalize_hir).expect("emit LegalizedFunc Rust");
    assert!(
        legalize_emitted
            .code
            .contains("profile_signature: \"\".to_string()"),
        "expected materialized profile_signature default in:\n{}",
        legalize_emitted.code
    );
    assert!(
        legalize_emitted
            .code
            .contains("profile_signature: \"custom_sig\".to_string()"),
        "expected explicit profile_signature override in:\n{}",
        legalize_emitted.code
    );
    let mut legalize_cleared =
        faber_emit_rust::document::decode_hir_document(&legalize_hir).expect("decode legalize HIR");
    clear_snapshot_field_inits(&mut legalize_cleared);
    let legalize_cleared_emitted = emit_loaded_unit(&legalize_cleared, &EmitOptions::default())
        .expect("emit cleared legalize");
    assert!(
        legalize_cleared_emitted
            .code
            .contains("profile_signature: \"\".to_string()"),
        "expected carried profile_signature default without snapshot inits"
    );
    assert!(
        legalize_cleared_emitted.code.contains("slots: Vec::new()"),
        "expected carried ir.Func slots default without snapshot inits"
    );
    assert!(
        legalize_cleared_emitted.code.contains("cc: None"),
        "expected carried ir.Func cc default without snapshot inits"
    );

    let source = dir.path().join("norma_defaults_probe.fab");
    std::fs::write(
        &source,
        r#"+++ toml
locale = "en"

+++ faber
import from "norma:console"
import from "norma:http/response"
import from "norma:sexp"

main {
    # Exact #2071 reproducer: sexp.Tree omits `quoted_symbols = empty`
    let sexp.Tree tree ← sexp.Tree {
        nodes ← empty,
        kids ← empty,
        root ← 0
    }

    # Imported nested struct default: Response omits status=0, headers=Headers{}, body=""
    let response.Response resp_default ← response.Response {}
    let response.Response resp_override ← response.Response { status ← 201, body ← "created" }

    let string line ← "quoted=§;status=§/§;body=§;hdr=§"(
        tree.quoted_symbols.length(),
        resp_default.status,
        resp_override.status,
        resp_override.body,
        resp_default.headers.entries.length()
    )
    console.out ⇇ "§\n"(line)
}
"#,
    )
    .expect("write probe");

    let Some(hir) = emit_hir_with_library_home(&source, dir.path()) else {
        return;
    };
    let emitted = emit_rust_document(&hir).expect("emit Rust document");
    assert!(
        emitted.code.contains("quoted_symbols:"),
        "expected materialized quoted_symbols in:\n{}",
        emitted.code
    );
    assert!(
        emitted.code.contains("headers:"),
        "expected materialized headers in:\n{}",
        emitted.code
    );

    let stdout = compile_and_run_generated_rust(&emitted.code, "norma_defaults_probe");
    assert_eq!(stdout.trim(), "quoted=0;status=0/201;body=created;hdr=0");

    let mut cleared_unit =
        faber_emit_rust::document::decode_hir_document(&hir).expect("decode norma probe HIR");
    clear_snapshot_field_inits(&mut cleared_unit);
    let emitted_cleared =
        emit_loaded_unit(&cleared_unit, &EmitOptions::default()).expect("emit cleared unit");
    let stdout_cleared =
        compile_and_run_generated_rust(&emitted_cleared.code, "norma_defaults_probe_cleared");
    assert_eq!(
        stdout_cleared.trim(),
        "quoted=0;status=0/201;body=created;hdr=0"
    );
}

#[test]
fn package_multi_module_materializes_imported_defaults_even_without_snapshot_inits() {
    let Some(_) = find_faber_bin() else {
        return;
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let src_dir = dir.path().join("src");
    std::fs::create_dir_all(&src_dir).expect("create src dir");
    std::fs::write(
        dir.path().join("faber.toml"),
        "[package]\nname = \"defaults_pkg\"\nversion = \"0.1.0\"\n[paths]\nentry = \"src/main.fab\"\n",
    )
    .expect("write faber.toml");

    std::fs::write(
        src_dir.join("nested.fab"),
        r#"+++ toml
locale = "en"

+++ faber
@ public
class Inner {
    mut signed code = 7
    mut string note = "inner-default"
}
"#,
    )
    .expect("write nested.fab");

    std::fs::write(
        src_dir.join("producer.fab"),
        r#"+++ toml
locale = "en"

+++ faber
import from "./nested"

@ public
enum Color {
    Red,
    Green,
    Blue
}

@ public
class Config {
    let string required_name
    mut list<signed> items = empty
    mut list<string> tags = ["a", "b"]
    mut string label = "uninterned-producer-label"
    mut string empty_text = ""
    mut signed count = -5
    mut float ratio = 2.5
    mut bool enabled = true
    mut signed ∪ none opt_none = null
    mut signed ∪ none opt_some = 42
    mut Color color = Color.Green
    mut nested.Inner inner = nested.Inner {}
}

@ public
class Boxed<T> {
    let T value
    mut string tag = "generic-default"
    mut list<T> extra = empty
}
"#,
    )
    .expect("write producer.fab");

    std::fs::write(
        src_dir.join("main.fab"),
        r#"+++ toml
locale = "en"

+++ faber
import from "norma:console"
import from "./nested"
import from "./producer"

main {
    let producer.Config defaulted ← producer.Config {
        required_name ← "req1"
    }
    let producer.Config overridden ← producer.Config {
        required_name ← "req2",
        label ← "override-label",
        count ← 99,
        enabled ← false,
        opt_none ← 11
    }
    let producer.Boxed<string> boxed ← producer.Boxed<string> {
        value ← "payload"
    }
    let signed n_val ← defaulted.opt_some ⁇ -1
    let signed o_val ← overridden.opt_none ⁇ -1
    let string out ← "§|§|§|§|§|§|§|§|§|§|§|§|§|§|§|§|§"(
        defaulted.required_name,
        defaulted.items.length(),
        defaulted.tags.length(),
        defaulted.label,
        defaulted.empty_text,
        defaulted.count,
        defaulted.enabled,
        n_val,
        defaulted.inner.code,
        defaulted.inner.note,
        overridden.label,
        overridden.count,
        overridden.enabled,
        o_val,
        boxed.value,
        boxed.tag,
        boxed.extra.length()
    )
    console.out ⇇ "§\n"(out)
}
"#,
    )
    .expect("write main.fab");

    let Some(nested_hir) = emit_hir_with_library_home(&src_dir.join("nested.fab"), dir.path())
    else {
        return;
    };
    let Some(producer_hir) = emit_hir_with_library_home(&src_dir.join("producer.fab"), dir.path())
    else {
        return;
    };
    let Some(main_hir) = emit_hir_with_library_home(&src_dir.join("main.fab"), dir.path()) else {
        return;
    };

    let package = EmitterPackage {
        version: 1,
        manifest: Some("[package]\nname = \"defaults_pkg\"\nversion = \"0.1.0\"\n".to_owned()),
        entry: Some("src/main.fab".to_owned()),
        device: None,
        test_focus: None,
        modules: vec![
            EmitterModule {
                source: "src/nested.fab".to_owned(),
                segments: vec!["nested".to_owned()],
                document: "units/nested.hir".to_owned(),
                imports: Vec::new(),
                providers: Vec::new(),
                module_digest: None,
                kind: "module".to_owned(),
                owner: None,
                unit_id: None,
            },
            EmitterModule {
                source: "src/producer.fab".to_owned(),
                segments: vec!["producer".to_owned()],
                document: "units/producer.hir".to_owned(),
                imports: vec![EmitterImport {
                    binding: "nested".to_owned(),
                    source: "src/nested.fab".to_owned(),
                }],
                providers: Vec::new(),
                module_digest: None,
                kind: "module".to_owned(),
                owner: None,
                unit_id: None,
            },
            EmitterModule {
                source: "src/main.fab".to_owned(),
                segments: Vec::new(),
                document: "units/main.hir".to_owned(),
                imports: vec![
                    EmitterImport {
                        binding: "nested".to_owned(),
                        source: "src/nested.fab".to_owned(),
                    },
                    EmitterImport {
                        binding: "producer".to_owned(),
                        source: "src/producer.fab".to_owned(),
                    },
                ],
                providers: Vec::new(),
                module_digest: None,
                kind: "module".to_owned(),
                owner: None,
                unit_id: None,
            },
        ],
    };

    let decode_cleared_units = || {
        let mut units = vec![
            faber_emit_rust::document::decode_hir_document(&nested_hir).expect("decode nested"),
            faber_emit_rust::document::decode_hir_document(&producer_hir).expect("decode producer"),
            faber_emit_rust::document::decode_hir_document(&main_hir).expect("decode main"),
        ];
        for unit in &mut units {
            clear_snapshot_field_inits(unit);
        }
        units
    };

    let emitted = emit_emitter_package(&package, decode_cleared_units(), &EmitOptions::default())
        .expect("emit package");
    assert!(
        emitted.code.contains("uninterned-producer-label"),
        "expected carried string default in:\n{}",
        emitted.code
    );
    assert!(
        emitted.code.contains("generic-default"),
        "expected carried generic default in:\n{}",
        emitted.code
    );

    let stdout = compile_and_run_generated_rust(&emitted.code, "defaults_pkg");
    assert_eq!(
        stdout.trim(),
        "req1|0|2|uninterned-producer-label||-5|true|42|7|inner-default|override-label|99|false|11|payload|generic-default|0"
    );
}

#[test]
fn emit_loaded_unit_materializes_carried_defaults_when_snapshot_init_is_none() {
    // Producer unit defines: Record { req: int, items: list<int> = empty, note: string = "producer_only_text" }
    let mut p_interner = Interner::new();
    let p_struct = p_interner.intern("Record");
    let p_req = p_interner.intern("req");
    let p_items = p_interner.intern("items");
    let p_note = p_interner.intern("note");
    let p_note_lit = p_interner.intern("producer_only_text");

    let mut p_types = TypeTable::new();
    let p_int_ty = p_types.intern(Type::Primitive(Primitive::Int));
    let p_str_ty = p_types.intern(Type::Primitive(Primitive::String));
    let p_list_ty = p_types.intern(Type::Array(p_int_ty));
    let p_struct_def = DefId(10);

    let producer_hir = HirModule {
        items: vec![HirItem {
            id: HirId(1),
            def_id: p_struct_def,
            annotations: Vec::new(),
            kind: HirItemKind::Struct(HirStruct {
                name: p_struct,
                type_params: Vec::new(),
                fields: vec![
                    HirField {
                        def_id: DefId(11),
                        name: p_req,
                        ty: p_int_ty,
                        modifier: None,
                        sponte: false,
                        annotations: Vec::new(),
                        init: None,
                        span: span(),
                    },
                    HirField {
                        def_id: DefId(12),
                        name: p_items,
                        ty: p_list_ty,
                        modifier: None,
                        sponte: false,
                        annotations: Vec::new(),
                        init: Some(HirExpression {
                            id: HirId(2),
                            kind: HirExpressionKind::Empty,
                            ty: Some(p_list_ty),
                            span: span(),
                        }),
                        span: span(),
                    },
                    HirField {
                        def_id: DefId(13),
                        name: p_note,
                        ty: p_str_ty,
                        modifier: None,
                        sponte: false,
                        annotations: Vec::new(),
                        init: Some(HirExpression {
                            id: HirId(3),
                            kind: HirExpressionKind::Literal(HirLiteral::String(p_note_lit)),
                            ty: Some(p_str_ty),
                            span: span(),
                        }),
                        span: span(),
                    },
                ],
                methods: Vec::new(),
                implements: Vec::new(),
            }),
            span: span(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    // Consumer unit: does NOT intern `"producer_only_text"` and has `init: None` on all StructFieldSnapshots!
    let mut c_interner = Interner::new();
    let c_import_path = c_interner.intern("pkg:producer");
    let c_binding = c_interner.intern("producer");
    let c_struct = c_interner.intern("Record");
    let c_req = c_interner.intern("req");
    let c_items = c_interner.intern("items");
    let c_note = c_interner.intern("note");

    let mut c_types = TypeTable::new();
    let c_int_ty = c_types.intern(Type::Primitive(Primitive::Int));
    let c_str_ty = c_types.intern(Type::Primitive(Primitive::String));
    let c_list_ty = c_types.intern(Type::Array(c_int_ty));
    let c_import_def = DefId(100);
    let c_struct_def = DefId(101);
    let c_struct_ty = c_types.intern(Type::Struct(c_struct_def));

    let consumer_hir = HirModule {
        items: vec![HirItem {
            id: HirId(10),
            def_id: c_import_def,
            annotations: Vec::new(),
            kind: HirItemKind::Import(HirImport {
                path: c_import_path,
                visibility: Visibility::Private,
                items: vec![HirImportItem {
                    def_id: c_import_def,
                    name: c_binding,
                    alias: None,
                }],
                selective: false,
                target: None,
            }),
            span: span(),
        }],
        entry: Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(13),
                kind: HirStatementKind::Expr(HirExpression {
                    id: HirId(14),
                    kind: HirExpressionKind::Struct(
                        c_struct_def,
                        vec![(
                            c_req,
                            HirExpression {
                                id: HirId(15),
                                kind: HirExpressionKind::Literal(HirLiteral::Int(7)),
                                ty: Some(c_int_ty),
                                span: span(),
                            },
                        )],
                    ),
                    ty: Some(c_struct_ty),
                    span: span(),
                }),
                span: span(),
            }],
            None,
            span(),
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let mut c_resolver = empty_resolver();
    c_resolver.file_interfaces.push((
        c_binding,
        FileInterfaceSnapshot {
            eligibility_contracts: Vec::new(),
            device_contracts: Vec::new(),
            exports: vec![(
                c_struct,
                FileExportSnapshot::Struct {
                    def_id: c_struct_def,
                    ty: c_struct_ty,
                    type_params: Vec::new(),
                    fields: vec![
                        StructFieldSnapshot {
                            name: c_req,
                            ty: c_int_ty,
                            optional: false,
                            required: true,
                            modifier: None,
                            visibility: MemberVisibility::Public,
                            init: None,
                        },
                        StructFieldSnapshot {
                            name: c_items,
                            ty: c_list_ty,
                            optional: false,
                            required: false,
                            modifier: None,
                            visibility: MemberVisibility::Public,
                            init: None,
                        },
                        StructFieldSnapshot {
                            name: c_note,
                            ty: c_str_ty,
                            optional: false,
                            required: false,
                            modifier: None,
                            visibility: MemberVisibility::Public,
                            init: None,
                        },
                    ],
                    methods: Vec::new(),
                    is_json: false,
                    implements: Vec::new(),
                },
            )],
            unavailable: Vec::new(),
            const_values: Vec::new(),
            const_members: Vec::new(),
            canonical_exports: Vec::new(),
            tensor_edge_policy_requirements: Vec::new(),
            field_walk_templates: Vec::new(),
            air_callables: Vec::new(),
            identity: Some(InterfaceLibraryIdentityWire {
                provider: "package".to_owned(),
                package: Some("pkg".to_owned()),
                module_path: vec!["producer".to_owned()],
            }),
            shader_contract_roles: Vec::new(),
            module_deprecation: None,
            deprecated: Vec::new(),
            deprecated_members: Vec::new(),
        },
    ));

    let mut providers = BTreeMap::new();
    providers.insert(
        "pkg:producer".to_owned(),
        LoadedProviderEntry::Unit(Box::new(LoadedProvider {
            artifact: ProviderMetadata {
                conversation_constructor: None,
                hir: producer_hir,
                resolver: empty_resolver(),
            },
            types: p_types,
            interner: p_interner,
            tensor_edge_policies: radix_hir::TensorEdgePolicyTable::default(),
            shape_obligations: radix_hir::shape_obligations::ShapeObligationTable::default(),
            radix_lanes: Vec::new(),
            kernel_eligibility: KernelEligibilityWire {
                functions: Vec::new(),
            },
            nested: BTreeMap::new(),
            local_constant_facts: Vec::new(),
        })),
    );

    let consumer_unit = make_loaded_unit(consumer_hir, c_resolver, c_interner, c_types, providers);
    let emitted =
        emit_loaded_unit(&consumer_unit, &EmitOptions::default()).expect("emit loaded unit");
    assert!(
        emitted.code.contains("items: Vec::new()"),
        "expected materialized items default in:\n{}",
        emitted.code
    );
    assert!(
        emitted
            .code
            .contains("note: \"producer_only_text\".to_string()"),
        "expected materialized uninterned string default in:\n{}",
        emitted.code
    );

    compile_and_run_generated_rust(&emitted.code, "synthetic_loaded_unit_defaults");
}
