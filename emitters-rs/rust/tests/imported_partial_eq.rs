//! Integration tests for Issue #2070: deriving `PartialEq` on carriers
//! holding imported genera, enums/unions, local union wrappers over imported
//! members, and nested `list<...>` fields via carried producer declarations.

use faber_emit_rust::{
    EmitOptions, emit_emitter_package, emit_loaded_unit, emit_rust_document,
    emit_rust_package_dir_with_options,
};
use radix_diagnostics::Span;
use radix_hir::{
    DefId, HirField, HirId, HirImport, HirImportItem, HirItem, HirItemKind, HirModule,
    HirPresentation, HirStruct, HirTypeParam, HirTypeParamConstraint, LibraryRegistry,
};
use radix_hir_fhir::artifact::{
    DisplayTokensWire, EnumVariantSnapshot, FileExportSnapshot, FileInterfaceSnapshot,
    FunctionFactTableWire, FunctionProvenanceTableWire, KernelEligibilityWire,
    KernelRequirementsWire, ResolverSnapshot, SourceIdentity, StructFieldSnapshot,
};
use radix_hir_fhir::emitter_package::{EmitterImport, EmitterModule, EmitterPackage};
use radix_hir_fhir::loaded::{
    LoadedProvider, LoadedProviderEntry, LoadedUnit, ProviderMetadata, UnitMetadata,
};
use radix_lexer::Interner;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_syntax::{GenericParamKind, MemberVisibility, Visibility};
use radix_types::{FuncSig, ParamType, Primitive, SemanticParamMode, Type, TypeId, TypeTable};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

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
        .expect("emitters-rs")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn emit_hir_with_library_home(input: &Path) -> Option<String> {
    let faber = find_faber_bin()?;
    let library_home = repo_root().join("native");
    let output = Command::new(faber)
        .args(["emit", "--target", "hir", "--library-home"])
        .arg(&library_home)
        .arg(input)
        .output()
        .expect("run faber emit --target hir");
    assert!(
        output.status.success(),
        "faber emit --target hir failed ({}): {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    Some(String::from_utf8(output.stdout).expect("valid utf-8 HIR document"))
}

fn compile_and_run_rustc(code: &str, name: &str) -> String {
    let runtime_path =
        faber_emit_rust::resolve_faber_runtime_path().expect("resolve embedded faber runtime");
    let dir = tempfile::tempdir().expect("tempdir for compiled test crate");
    std::fs::create_dir_all(dir.path().join("src")).expect("create src dir");
    std::fs::write(
        dir.path().join("Cargo.toml"),
        format!(
            "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[dependencies]\nfaber = {{ path = \"{}\" }}\n",
            runtime_path.display()
        ),
    )
    .expect("write Cargo.toml");
    std::fs::write(dir.path().join("src/main.rs"), code).expect("write src/main.rs");

    let build = Command::new("cargo")
        .args(["run", "--quiet", "--offline"])
        .current_dir(dir.path())
        .output()
        .expect("compile and run generated crate");
    assert!(
        build.status.success(),
        "generated Rust failed to compile/run:\nstderr:\n{}\n\ngenerated source:\n{code}",
        String::from_utf8_lossy(&build.stderr)
    );
    String::from_utf8(build.stdout).expect("utf-8 stdout")
}

fn span() -> Span {
    Span::new(0, 0)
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

fn empty_module(items: Vec<HirItem>) -> HirModule {
    HirModule {
        items,
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn make_unit(
    path: &str,
    hir: HirModule,
    types: TypeTable,
    interner: Interner,
    resolver: ResolverSnapshot,
    provider_units: BTreeMap<String, LoadedProviderEntry>,
) -> LoadedUnit {
    LoadedUnit {
        artifact: UnitMetadata {
            schema_version: 1,
            shape_hash: 0,
            source_identity: SourceIdentity {
                relative_path: path.to_owned(),
                content_hash: String::new(),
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
            capability_provenance: FunctionProvenanceTableWire::default(),
            kernel_requirements: KernelRequirementsWire::default(),
            kernel_eligibility: KernelEligibilityWire::default(),
            display_tokens: DisplayTokensWire {
                true_: "verum".to_owned(),
                false_: "falsum".to_owned(),
                none: "nihil".to_owned(),
                tuple: "iuncta".to_owned(),
            },
            conversation_constructor: None,
            discard_binding_exprs: Vec::new(),
            deprecations: Default::default(),
        },
        types,
        interner,
        tensor_edge_policies: Default::default(),
        shape_obligations: Default::default(),
        provider_units,
        failable_facts: Default::default(),
        cli_program: None,
        display_tokens: DisplayTokens::latin(),
    }
}

#[test]
fn norma_isa_carriers_and_union_wrappers_derive_partial_eq_and_compile() {
    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join("isa_eq.fab");
    std::fs::write(
        &src,
        r#"+++ toml
locale = "en"
+++ faber
import from "norma:isa/ir"
import from "norma:isa/profile"
import from "norma:isa/reg_plan"

enum LocationKind {
    Register,
    StackSlot
}

class Location {
    let LocationKind kind
    let signed index
    let ir.ScalarTy ty
}

class LimbOrder {
    let profile.Endian endian
    let signed lo_index
    let signed hi_index
}

union AbiLocation {
    Gpr {
        reg_plan.PhysReg reg
    },
    Stack {
        signed offset_bytes
    }
}

class CallSignatureLayout {
    let list<AbiLocation> arg_locs
    let ir.ScalarTy ∪ reg_plan.PhysReg tag_or_reg
}

fn loc_eq(Location a, Location b) → bool {
    return a ≡ b
}

fn order_eq(LimbOrder a, LimbOrder b) → bool {
    return a ≡ b
}

fn locs_eq(list<AbiLocation> a, list<AbiLocation> b) → bool {
    return a ≡ b
}

fn layout_eq(CallSignatureLayout a, CallSignatureLayout b) → bool {
    return a ≡ b
}
"#,
    )
    .expect("write isa_eq.fab");

    let Some(hir_doc) = emit_hir_with_library_home(&src) else {
        return;
    };
    let emitted = emit_rust_document(&hir_doc).expect("emit Rust for isa_eq.fab");
    let code = emitted.code;

    assert!(
        code.contains("#[derive(Clone, PartialEq)]\npub struct Location"),
        "Location must derive PartialEq:\n{code}"
    );
    assert!(
        code.contains("#[derive(Clone, PartialEq)]\npub struct LimbOrder"),
        "LimbOrder must derive PartialEq:\n{code}"
    );
    assert!(
        code.contains("#[derive(Clone, PartialEq)]\npub enum AbiLocation"),
        "AbiLocation must derive PartialEq:\n{code}"
    );
    assert!(
        code.contains("#[derive(Clone, PartialEq)]\npub struct CallSignatureLayout"),
        "CallSignatureLayout must derive PartialEq:\n{code}"
    );
    assert!(
        code.contains("#[derive(Clone, Debug, PartialEq)]\npub enum __U_ScalarTy_PhysReg"),
        "union wrapper over imported members must derive PartialEq:\n{code}"
    );
    assert!(
        code.contains("p_a == p_b"),
        "must emit == comparison:\n{code}"
    );

    // Also compile and run `LimbOrder` importing real `norma:isa/profile.Endian` end-to-end.
    let runnable_src = dir.path().join("isa_runnable_eq.fab");
    std::fs::write(
        &runnable_src,
        r#"+++ toml
locale = "en"
+++ faber
import from "norma:isa/profile"

class LimbOrder {
    let profile.Endian endian
    let signed lo_index
    let signed hi_index
}

fn order_eq(LimbOrder a, LimbOrder b) → bool {
    return a ≡ b
}
"#,
    )
    .expect("write isa_runnable_eq.fab");
    let runnable_hir = emit_hir_with_library_home(&runnable_src).expect("emit runnable HIR");
    let runnable_code = emit_rust_document(&runnable_hir)
        .expect("emit runnable Rust")
        .code;
    let harness = format!(
        r#"{runnable_code}

fn main() {{
    let o1 = LimbOrder {{ endian: profile::Endian::Little, lo_index: 0, hi_index: 1 }};
    let o2 = LimbOrder {{ endian: profile::Endian::Little, lo_index: 0, hi_index: 1 }};
    let o3 = LimbOrder {{ endian: profile::Endian::Big, lo_index: 0, hi_index: 1 }};
    assert!(order_eq(o1.clone(), o2));
    assert!(!order_eq(o1, o3));
    println!("ok");
}}
"#
    );
    let stdout = compile_and_run_rustc(&harness, "isa_eq_smoke");
    assert_eq!(stdout.trim(), "ok");
}

#[test]
fn package_and_library_emission_derive_partial_eq_across_local_and_transitive_modules() {
    let Some(faber) = find_faber_bin() else {
        return;
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join("src");
    std::fs::create_dir(&src).expect("create src");
    std::fs::write(
        dir.path().join("faber.toml"),
        r#"[package]
name = "isa_pkg"
version = "0.1.0"
edition = "balbus"
[library]
provider = "isa_pkg"
[paths]
source = "src"
[build]
kind = "lib"
targets = ["rust"]
[locale]
locale = "en"
"#,
    )
    .expect("write faber.toml");
    std::fs::write(
        src.join("leaf.fab"),
        r#"+++ toml
locale = "en"
+++ faber
@ public
enum LeafTag {
    Alpha,
    Beta
}
"#,
    )
    .expect("write leaf.fab");
    std::fs::write(
        src.join("mid.fab"),
        r#"+++ toml
locale = "en"
+++ faber
import from "./leaf" let leaf

@ public
class PhysReg {
    let signed id
    let leaf.LeafTag tag
}

@ public
union ScalarVal {
    Int {
        signed v
    },
    Tagged {
        leaf.LeafTag tag
    }
}
"#,
    )
    .expect("write mid.fab");
    std::fs::write(
        src.join("consumer.fab"),
        r#"+++ toml
locale = "en"
+++ faber
import from "./mid" let mid
import from "./mid" let { PhysReg }

@ public
class Carrier {
    let PhysReg reg
    let mid.ScalarVal scalar
    let list<mid.ScalarVal> items
}

@ public
union Wrapper {
    Reg {
        mid.PhysReg reg
    },
    Empty
}

@ public
fn same_carrier(Carrier a, Carrier b) → bool {
    return a ≡ b
}

@ public
fn same_wrappers(list<Wrapper> a, list<Wrapper> b) → bool {
    return a ≡ b
}
"#,
    )
    .expect("write consumer.fab");

    let transport = dir.path().join("transport");
    std::fs::create_dir(&transport).expect("create transport");
    let modules = [
        ("src/leaf.fab", vec!["leaf"], "leaf.fab", vec![]),
        (
            "src/mid.fab",
            vec!["mid"],
            "mid.fab",
            vec![("leaf", "src/leaf.fab")],
        ),
        (
            "src/consumer.fab",
            vec!["consumer"],
            "consumer.fab",
            vec![("mid", "src/mid.fab"), ("./mid", "src/mid.fab")],
        ),
    ];
    let mut mod_json = Vec::new();
    for (source, segments, doc, imports) in &modules {
        let out = Command::new(&faber)
            .args(["emit", "--target", "hir"])
            .arg(dir.path().join(source))
            .output()
            .expect("emit hir");
        assert!(
            out.status.success(),
            "hir emit failed for {source}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let hir_text = String::from_utf8(out.stdout).expect("utf-8");
        let hir_body = faber_emit_rust::select_hir_section(&hir_text).expect("HIR section");
        std::fs::write(transport.join(doc), format!("+++ sexp hir\n{hir_body}"))
            .expect("write transport doc");
        let imports_json: Vec<_> = imports
            .iter()
            .map(|(binding, src_path)| serde_json::json!({"binding": binding, "source": src_path}))
            .collect();
        mod_json.push(serde_json::json!({
            "source": source,
            "segments": segments,
            "document": doc,
            "imports": imports_json,
            "providers": [],
        }));
    }
    let pkg_json = serde_json::json!({
        "version": 1,
        "manifest": "[package]\nname = \"isa_pkg\"\nversion = \"0.1.0\"\n[build]\nkind = \"lib\"\n",
        "entry": serde_json::Value::Null,
        "modules": mod_json,
        "device": serde_json::Value::Null,
    });
    std::fs::write(
        transport.join("package.json"),
        serde_json::to_vec(&pkg_json).expect("serialize package.json"),
    )
    .expect("write package.json");

    let emitted = emit_rust_package_dir_with_options(
        &transport,
        &EmitOptions {
            omit_entry: true,
            ..EmitOptions::default()
        },
    )
    .expect("emit library package");
    let code = emitted.code;
    assert!(
        code.contains("#[derive(Clone, PartialEq)]\n    pub struct Carrier"),
        "Carrier in library package must derive PartialEq:\n{code}"
    );
    assert!(
        code.contains("#[derive(Clone, PartialEq)]\n    pub enum Wrapper"),
        "Wrapper in library package must derive PartialEq:\n{code}"
    );
    assert!(
        code.contains("p_a == p_b"),
        "must emit == comparison:\n{code}"
    );

    let harness = format!(
        r#"{code}

fn main() {{
    let r = mid::PhysReg {{ id: 3, tag: leaf::LeafTag::Beta }};
    let s = mid::ScalarVal::Tagged {{ tag: leaf::LeafTag::Beta }};
    let c1 = consumer::Carrier {{ reg: r.clone(), scalar: s.clone(), items: vec![s.clone()] }};
    let c2 = consumer::Carrier {{ reg: r.clone(), scalar: s.clone(), items: vec![s] }};
    assert!(consumer::same_carrier(c1, c2));

    let w1 = vec![consumer::Wrapper::Reg {{ reg: r.clone() }}, consumer::Wrapper::Empty];
    let w2 = vec![consumer::Wrapper::Reg {{ reg: r }}, consumer::Wrapper::Empty];
    assert!(consumer::same_wrappers(w1, w2));
    println!("pkg-ok");
}}
"#
    );
    let stdout = compile_and_run_rustc(&harness, "isa_pkg_smoke");
    assert_eq!(stdout.trim(), "pkg-ok");
}

#[test]
fn uncarried_producer_refuses_partial_eq_even_with_snapshot_fields() {
    let mut c_int = Interner::new();
    let mut c_types = TypeTable::new();
    let c_int_ty = c_types.primitive(Primitive::Int);
    let ns_sym = c_int.intern("p");
    let ns_def = DefId(10);
    let imp_path = c_int.intern("pkg:uncarried");
    let p_struct_def = DefId(20);
    let p_struct_name = c_int.intern("RemoteStruct");
    let p_struct_ty = c_types.intern(Type::Struct(p_struct_def));
    let p_enum_def = DefId(21);
    let p_enum_name = c_int.intern("RemoteEnum");
    let p_enum_ty = c_types.intern(Type::Enum(p_enum_def));
    let local_def = DefId(30);
    let local_name = c_int.intern("LocalCarrier");
    let f1 = c_int.intern("s");
    let f2 = c_int.intern("e");

    let mut resolver = empty_resolver();
    resolver.module_bindings.push((ns_def, ns_sym));
    resolver.used_namespaces.push(ns_sym);
    resolver
        .namespace_exports
        .push((ns_sym, vec![p_struct_name, p_enum_name]));
    resolver.file_interfaces.push((
        ns_sym,
        FileInterfaceSnapshot {
            eligibility_contracts: Vec::new(),
            device_contracts: Vec::new(),
            exports: vec![
                (
                    p_struct_name,
                    FileExportSnapshot::Struct {
                        def_id: p_struct_def,
                        ty: p_struct_ty,
                        type_params: Vec::new(),
                        fields: vec![StructFieldSnapshot {
                            name: f1,
                            ty: c_int_ty,
                            optional: false,
                            required: true,
                            modifier: None,
                            visibility: MemberVisibility::Public,
                            init: None,
                        }],
                        methods: Vec::new(),
                        is_json: false,
                        implements: Vec::new(),
                    },
                ),
                (
                    p_enum_name,
                    FileExportSnapshot::Enum {
                        def_id: p_enum_def,
                        ty: p_enum_ty,
                        variants: vec![EnumVariantSnapshot {
                            def_id: DefId(22),
                            name: c_int.intern("Unit"),
                            fields: Vec::new(),
                            payload_unresolved: false,
                        }],
                        shared_fields: Vec::new(),
                    },
                ),
            ],
            unavailable: Vec::new(),
            const_values: Vec::new(),
            const_members: Vec::new(),
            canonical_exports: Vec::new(),
            tensor_edge_policy_requirements: Vec::new(),
            field_walk_templates: Vec::new(),
            air_callables: Vec::new(),
            identity: None,
            shader_contract_roles: Vec::new(),
            module_deprecation: None,
            deprecated: Vec::new(),
            deprecated_members: Vec::new(),
        },
    ));

    let hir = empty_module(vec![
        HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: DefId(11),
            kind: HirItemKind::Import(HirImport {
                path: imp_path,
                visibility: Visibility::Private,
                items: vec![HirImportItem {
                    def_id: ns_def,
                    name: ns_sym,
                    alias: None,
                }],
                selective: false,
                target: None,
            }),
            span: span(),
        },
        HirItem {
            annotations: Vec::new(),
            id: HirId(2),
            def_id: local_def,
            kind: HirItemKind::Struct(HirStruct {
                name: local_name,
                type_params: Vec::new(),
                fields: vec![
                    HirField {
                        def_id: DefId(201),
                        name: f1,
                        ty: p_struct_ty,
                        modifier: None,
                        sponte: false,
                        annotations: Vec::new(),
                        init: None,
                        span: span(),
                    },
                    HirField {
                        def_id: DefId(202),
                        name: f2,
                        ty: p_enum_ty,
                        modifier: None,
                        sponte: false,
                        annotations: Vec::new(),
                        init: None,
                        span: span(),
                    },
                ],
                methods: Vec::new(),
                implements: Vec::new(),
            }),
            span: span(),
        },
    ]);

    // Provider unit exists for import resolution, but its HIR does NOT carry
    // the producer nominal declarations: populated snapshot alone must refuse PartialEq.
    let mut provider_units = BTreeMap::new();
    provider_units.insert(
        "pkg:uncarried".to_owned(),
        LoadedProviderEntry::Unit(Box::new(LoadedProvider {
            artifact: ProviderMetadata {
                conversation_constructor: None,
                hir: empty_module(Vec::new()),
                resolver: empty_resolver(),
            },
            types: TypeTable::new(),
            interner: Interner::new(),
            tensor_edge_policies: Default::default(),
            shape_obligations: Default::default(),
            radix_lanes: Vec::new(),
            kernel_eligibility: KernelEligibilityWire::default(),
            nested: BTreeMap::new(),
            local_constant_facts: Vec::new(),
        })),
    );
    let unit = make_unit(
        "src/consumer.fab",
        hir,
        c_types,
        c_int,
        resolver,
        provider_units,
    );
    let out = emit_loaded_unit(&unit, &EmitOptions::default()).expect("emit unit");
    assert!(
        !out.code.contains("PartialEq"),
        "uncarried producer snapshot must not grant PartialEq:\n{}",
        out.code
    );
}

#[test]
fn package_refuses_partial_eq_for_type_param_unmapped_nominal_and_noncomparable_producer() {
    // Producer defines:
    // 1. `GenericBox<T> { T value }` -> Type::Param unmappable => refuse
    // 2. `HiddenWrap { Hidden h }` where `Hidden` is unexported => unmapped nominal => refuse
    // 3. `ClosureHolder { (signed) -> signed f }` -> noncomparable field => refuse
    // 4. `FloatHolder { float x }` -> PartialEq yes, Eq/Hash no
    let mut p_int = Interner::new();
    let mut p_types = TypeTable::new();
    let p_int_ty = p_types.primitive(Primitive::Int);
    let p_float_ty = p_types.primitive(Primitive::Float);
    let t_sym = p_int.intern("T");
    let p_param_ty = p_types.intern(Type::Param(t_sym));
    let p_fn_ty = p_types.function(FuncSig {
        type_params: Vec::new(),
        params: vec![ParamType {
            ty: p_int_ty,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: p_int_ty,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    });
    let hidden_def = DefId(90);
    let hidden_ty = p_types.intern(Type::Struct(hidden_def));

    let p_generic_def = DefId(10);
    let p_unmapped_def = DefId(11);
    let p_closure_def = DefId(12);
    let p_float_def = DefId(13);

    let f_sym = p_int.intern("val");
    let p_hir = empty_module(vec![
        HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: p_generic_def,
            kind: HirItemKind::Struct(HirStruct {
                name: p_int.intern("GenericBox"),
                type_params: vec![HirTypeParam {
                    def_id: DefId(20),
                    name: t_sym,
                    kind: GenericParamKind::Type,
                    constraint: HirTypeParamConstraint::Any,
                    default: None,
                    domain: None,
                    span: span(),
                }],
                fields: vec![HirField {
                    def_id: DefId(21),
                    name: f_sym,
                    ty: p_param_ty,
                    modifier: None,
                    sponte: false,
                    annotations: Vec::new(),
                    init: None,
                    span: span(),
                }],
                methods: Vec::new(),
                implements: Vec::new(),
            }),
            span: span(),
        },
        HirItem {
            annotations: Vec::new(),
            id: HirId(2),
            def_id: p_unmapped_def,
            kind: HirItemKind::Struct(HirStruct {
                name: p_int.intern("HiddenWrap"),
                type_params: Vec::new(),
                fields: vec![HirField {
                    def_id: DefId(22),
                    name: f_sym,
                    ty: hidden_ty,
                    modifier: None,
                    sponte: false,
                    annotations: Vec::new(),
                    init: None,
                    span: span(),
                }],
                methods: Vec::new(),
                implements: Vec::new(),
            }),
            span: span(),
        },
        HirItem {
            annotations: Vec::new(),
            id: HirId(3),
            def_id: p_closure_def,
            kind: HirItemKind::Struct(HirStruct {
                name: p_int.intern("ClosureHolder"),
                type_params: Vec::new(),
                fields: vec![HirField {
                    def_id: DefId(23),
                    name: f_sym,
                    ty: p_fn_ty,
                    modifier: None,
                    sponte: false,
                    annotations: Vec::new(),
                    init: None,
                    span: span(),
                }],
                methods: Vec::new(),
                implements: Vec::new(),
            }),
            span: span(),
        },
        HirItem {
            annotations: Vec::new(),
            id: HirId(4),
            def_id: p_float_def,
            kind: HirItemKind::Struct(HirStruct {
                name: p_int.intern("FloatHolder"),
                type_params: Vec::new(),
                fields: vec![HirField {
                    def_id: DefId(24),
                    name: f_sym,
                    ty: p_float_ty,
                    modifier: None,
                    sponte: false,
                    annotations: Vec::new(),
                    init: None,
                    span: span(),
                }],
                methods: Vec::new(),
                implements: Vec::new(),
            }),
            span: span(),
        },
        HirItem {
            annotations: Vec::new(),
            id: HirId(5),
            def_id: hidden_def,
            kind: HirItemKind::Struct(HirStruct {
                name: p_int.intern("Hidden"),
                type_params: Vec::new(),
                fields: vec![HirField {
                    def_id: DefId(25),
                    name: f_sym,
                    ty: p_int_ty,
                    modifier: None,
                    sponte: false,
                    annotations: Vec::new(),
                    init: None,
                    span: span(),
                }],
                methods: Vec::new(),
                implements: Vec::new(),
            }),
            span: span(),
        },
    ]);
    let producer_unit = make_unit(
        "src/producer.fab",
        p_hir,
        p_types,
        p_int,
        empty_resolver(),
        BTreeMap::new(),
    );

    let mut c_int = Interner::new();
    let mut c_types = TypeTable::new();
    let c_int_ty = c_types.primitive(Primitive::Int);
    let c_ns_def = DefId(500);
    let c_ns_sym = c_int.intern("p");
    let c_imp_path = c_int.intern("./producer");
    let c_generic_def = DefId(501);
    let c_unmapped_def = DefId(502);
    let c_closure_def = DefId(503);
    let c_float_def = DefId(504);
    let c_generic_name = c_int.intern("GenericBox");
    let c_unmapped_name = c_int.intern("HiddenWrap");
    let c_closure_name = c_int.intern("ClosureHolder");
    let c_float_name = c_int.intern("FloatHolder");

    let c_generic_ty = c_types.intern(Type::Struct(c_generic_def));
    let c_generic_applied_ty = c_types.intern(Type::Applied(
        c_generic_ty,
        vec![radix_types::AppliedArg::Type(c_int_ty)],
    ));
    let c_unmapped_ty = c_types.intern(Type::Struct(c_unmapped_def));
    let c_closure_ty = c_types.intern(Type::Struct(c_closure_def));
    let c_float_ty = c_types.intern(Type::Struct(c_float_def));

    let f_sym = c_int.intern("x");
    let mut c_resolver = empty_resolver();
    c_resolver.module_bindings.push((c_ns_def, c_ns_sym));
    c_resolver.used_namespaces.push(c_ns_sym);
    c_resolver.namespace_exports.push((
        c_ns_sym,
        vec![
            c_generic_name,
            c_unmapped_name,
            c_closure_name,
            c_float_name,
        ],
    ));
    c_resolver.file_interfaces.push((
        c_ns_sym,
        FileInterfaceSnapshot {
            eligibility_contracts: Vec::new(),
            device_contracts: Vec::new(),
            exports: vec![
                (
                    c_generic_name,
                    FileExportSnapshot::Type {
                        ty: c_generic_ty,
                        def_id: Some(c_generic_def),
                    },
                ),
                (
                    c_unmapped_name,
                    FileExportSnapshot::Type {
                        ty: c_unmapped_ty,
                        def_id: Some(c_unmapped_def),
                    },
                ),
                (
                    c_closure_name,
                    FileExportSnapshot::Type {
                        ty: c_closure_ty,
                        def_id: Some(c_closure_def),
                    },
                ),
                (
                    c_float_name,
                    FileExportSnapshot::Type {
                        ty: c_float_ty,
                        def_id: Some(c_float_def),
                    },
                ),
            ],
            unavailable: Vec::new(),
            const_values: Vec::new(),
            const_members: Vec::new(),
            canonical_exports: Vec::new(),
            tensor_edge_policy_requirements: Vec::new(),
            field_walk_templates: Vec::new(),
            air_callables: Vec::new(),
            identity: None,
            shader_contract_roles: Vec::new(),
            module_deprecation: None,
            deprecated: Vec::new(),
            deprecated_members: Vec::new(),
        },
    ));

    let make_holder =
        |hir_id: u32, def_id: DefId, name: &str, ty: TypeId, int: &mut Interner| HirItem {
            annotations: Vec::new(),
            id: HirId(hir_id),
            def_id,
            kind: HirItemKind::Struct(HirStruct {
                name: int.intern(name),
                type_params: Vec::new(),
                fields: vec![HirField {
                    def_id: DefId(hir_id * 100 + 1),
                    name: f_sym,
                    ty,
                    modifier: None,
                    sponte: false,
                    annotations: Vec::new(),
                    init: None,
                    span: span(),
                }],
                methods: Vec::new(),
                implements: Vec::new(),
            }),
            span: span(),
        };
    let h_generic = make_holder(
        2,
        DefId(601),
        "UsesGeneric",
        c_generic_applied_ty,
        &mut c_int,
    );
    let h_unmapped = make_holder(3, DefId(602), "UsesUnmapped", c_unmapped_ty, &mut c_int);
    let h_closure = make_holder(4, DefId(603), "UsesClosure", c_closure_ty, &mut c_int);
    let h_float = make_holder(5, DefId(604), "UsesFloat", c_float_ty, &mut c_int);

    let c_hir = empty_module(vec![
        HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: DefId(510),
            kind: HirItemKind::Import(HirImport {
                path: c_imp_path,
                visibility: Visibility::Private,
                items: vec![HirImportItem {
                    def_id: c_ns_def,
                    name: c_ns_sym,
                    alias: None,
                }],
                selective: false,
                target: None,
            }),
            span: span(),
        },
        h_generic,
        h_unmapped,
        h_closure,
        h_float,
    ]);
    let consumer_unit = make_unit(
        "src/consumer.fab",
        c_hir,
        c_types,
        c_int,
        c_resolver,
        BTreeMap::new(),
    );

    let pkg = EmitterPackage {
        version: 1,
        manifest: Some(
            "[package]\nname = \"neg_pkg\"\nversion = \"0.1.0\"\n\n[build]\nkind = \"lib\"\n"
                .to_owned(),
        ),
        entry: None,
        modules: vec![
            EmitterModule {
                source: "src/producer.fab".to_owned(),
                segments: vec!["producer".to_owned()],
                document: "producer.fab".to_owned(),
                imports: Vec::new(),
                providers: Vec::new(),
                module_digest: None,
                kind: "module".to_owned(),
                owner: None,
                unit_id: None,
            },
            EmitterModule {
                source: "src/consumer.fab".to_owned(),
                segments: vec!["consumer".to_owned()],
                document: "consumer.fab".to_owned(),
                imports: vec![EmitterImport {
                    binding: "p".to_owned(),
                    source: "src/producer.fab".to_owned(),
                }],
                providers: Vec::new(),
                module_digest: None,
                kind: "module".to_owned(),
                owner: None,
                unit_id: None,
            },
        ],
        device: None,
        test_focus: None,
    };

    let out = emit_emitter_package(
        &pkg,
        vec![producer_unit, consumer_unit],
        &EmitOptions::default(),
    )
    .expect("emit negative package");
    assert!(
        out.code
            .contains("#[derive(Clone)]\n    pub struct UsesGeneric"),
        "Type::Param in carried producer must refuse PartialEq:\n{}",
        out.code
    );
    assert!(
        out.code
            .contains("#[derive(Clone)]\n    pub struct UsesUnmapped"),
        "unmapped field nominal in carried producer must refuse PartialEq:\n{}",
        out.code
    );
    assert!(
        out.code
            .contains("#[derive(Clone)]\n    pub struct UsesClosure"),
        "noncomparable closure in carried producer must refuse PartialEq:\n{}",
        out.code
    );
    assert!(
        out.code
            .contains("#[derive(Clone, PartialEq)]\n    pub struct UsesFloat"),
        "float carried producer preserves PartialEq without Eq/Hash:\n{}",
        out.code
    );
}
