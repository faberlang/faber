//! Three-seam Gradus CPU MIR/JIT audit and linked-case CPU JIT regression.
//!
//! Seam audit on the Radix baseline (`31210f2de1` / live `main`):
//! 1. Nested tensor receiver calls and nominal metadata
//!    - Fixture: self-provider `tensorlib` (`dtype.fab`, `shape.fab`, `tensor.fab`, `tensor.proba`)
//!      modeling Gradus `cache.proba` / `decode.proba` calls `t.get(...)` and `c.key().shape()` on
//!      linked library nominals carrying nested sibling enums (`dtype.DType`, `TensorError`,
//!      `shape.ShapeError`).
//!    - Expected behavior: `c.key().shape()` returns `[1, 4]` (length 2, elements 1 and 4),
//!      `t.get([0])` returns `1.0`, `c.key().get([2])` returns `3.0`, and `t.get([])` throws
//!      `TensorError::OutOfBounds` caught in `do`/`catch`.
//!    - First failing boundary: historically package MIR linking (`radix-program`, unrewritten
//!      `MethodCall` or unremapped nominal `DefId`s). On baseline, no failure reproduced: linking
//!      and linked-case CPU JIT execution both pass (coverage only; no measured blocker reduction).
//!    - Owning code: `crates/radix-program/src/mir/link.rs` (`link_library_method_targets`),
//!      `crates/radix-program/src/mir/lower_package.rs` (nominal/enum remap and metadata merge),
//!      `crates/radix-mir-lower/src/lower/context.rs` (`record_imported_linked_method_targets`),
//!      and `crates/radix-mir-clif/src/emit.rs` (`emit_jit_function`).
//!    - Coverage distinction: `crates/radix-program/src/mir/method_call_mir_test.rs` covers package
//!      linking and MIR-interpreter execution (`#[cfg(all(test, feature = "interpreter"))]`);
//!      `gradus_nested_tensor_methods_cpu_jit` below covers linked-case CPU JIT execution via
//!      `emit_jit_function` (`#[cfg(all(test, feature = "mir-clif"))]`).
//! 2. Sibling-unit diagnostic-text remapping
//!    - Fixture: `crates/radix-program/src/mir/lowering_symbol_remap_test.rs` (sibling lockstep
//!      loop interning `"iteration sources must have equal length"` during lowering).
//!    - Expected behavior: post-lowering text symbols remap from the lowering interner into the
//!      merged package interner without out-of-range `Interner::resolve` panics.
//!    - First failing boundary: historically package MIR remapping (`radix-program`). Fixed on
//!      main; not reopened without a fresh failure.
//!    - Owning code: `crates/radix-program/src/mir/lower_package.rs` (`source_interner =
//!      lowered.interner.clone()`), `crates/radix-program/src/mir/lower.rs`
//!      (`remap_lowered_program_text_symbols`), and `crates/radix-program/src/mir/remap.rs`
//!      (`remap_program_text_symbols`).
//!    - Coverage distinction: `sibling_lowering_added_text_symbols_remap_into_merged_interner`
//!      proves linking and merged interner/MIR remapping; CPU JIT execution is separate and not
//!      claimed by that linking test.
//! 3. Imported size-generic field projection
//!    - Fixture: `crates/radix-mir-lower/src/lower/context_test.rs`
//!      (`imported_size_generic_struct_registers_ordered_params_and_validates_projection`) and
//!      `crates/radix-program/src/mir/applied_size_field_link_test.rs`
//!      (`package_test_imported_size_class_field_projection_links`,
//!      `library_self_import_size_class_field_projection_links`).
//!    - Expected behavior: imported multi-`size` generic classes retain ordered `struct_type_params`
//!      through lowering and package merging so `Applied` field projections validate.
//!    - First failing boundary: historically HIR-to-MIR lowering (`radix-mir-lower`) and package
//!      MIR metadata merge (`radix-program`). Fixed on main.
//!    - Owning code: `crates/radix-mir-lower/src/lower/context.rs` (`struct_type_params` for
//!      imported structs) and `crates/radix-program/src/mir/lower.rs` (merged
//!      `struct_type_params` remap).
//!    - Coverage distinction: lowering validation (`radix-mir-lower`) and package test-link plus
//!      optional MIR-interpreter execution (`radix-program`) are covered; CPU JIT execution is
//!      separate and unverified by those tests.
//!
//! Historical Paper 10 111-case census: explicitly unverified in this self-contained Radix tree;
//! source skips, runtime/assertion failures, and multi-case fan-out from one compiler boundary
//! remain distinct.

use super::*;

const DTYPE_LIB: &str = r#"+++
locale = "en"
+++
@ public { }
union DType {
    F32 { },
    I32 { }
}

@ public { }
fn f32() → DType {
    return variant F32 {}
}
"#;

const SHAPE_LIB: &str = r#"+++
locale = "en"
+++
@ public { }
union ShapeError {
    Negative {
        string message
    }
}

@ public { }
fn numel(list<int> shape) → int ⇥ ShapeError {
    mut int product ← 1
    for from shape let dim {
        require dim ≽ 0 throw variant Negative { message = "neg" }
        product ← product * dim
    }
    return product
}

@ public { }
fn message(ShapeError err) → string {
    match err {
        case Negative let message {
            return message
        }
    }
}
"#;

const TENSOR_LIB: &str = r#"+++
locale = "en"
+++
import from "tensorlib:dtype" dtype
import from "tensorlib:shape" shape

@ public { }
union TensorError {
    OutOfBounds {
        string message
    },
    InvalidShape {
        string message
    }
}

@ public { }
class Tensor {
    mut dtype.DType dtype
    mut list<f32> data
    mut list<int> shape

    fn shape() → list<int> {
        return self.shape
    }

    fn get(list<int> indices) → f32 ⇥ TensorError {
        require indices.length() ≽ 1 throw variant OutOfBounds { message = "empty" }
        let int i ← indices.get(0) coalesce 0
        return self.data.get(i) coalesce 0.0
    }
}

@ private { }
fn _numel_shape(list<int> shape) → int ⇥ TensorError {
    do {
        return shape.numel(shape)
    }
    catch err {
        let string c ← shape.message(err)
        throw variant InvalidShape { message = c }
    }
}

@ public { }
fn construct(list<f32> data, list<int> shape) → Tensor ⇥ TensorError {
    let int product ← _numel_shape(shape)
    require data.length() ≡ product throw variant OutOfBounds { message = "mismatch" }
    return Tensor { dtype = dtype.f32(), data = data, shape = shape }
}

@ public { }
class Cache {
    mut Tensor key

    fn key() → Tensor {
        return self.key
    }
}

@ public { }
fn sample() → Cache {
    mut Tensor t ← Tensor { dtype = dtype.f32(), data = [], shape = [] }
    do {
        t ← construct([1.0, 2.0, 3.0, 4.0], [1, 4])
    }
    catch err {
        return Cache { key = t }
    }
    return Cache { key = t }
}
"#;

const TENSOR_PROBA: &str = r#"+++
locale = "en"
+++
import from "tensorlib:tensor" tensor

fn prove_nested_tensor_methods() {
    let tensor.Cache c ← tensor.sample()
    let list<int> shape ← c.key().shape()
    print shape.length()
    print shape.get(0) coalesce -1
    print shape.get(1) coalesce -1
    let tensor.Tensor t ← c.key()
    do {
        print t.get([0])
        print c.key().get([2])
    }
    catch err {
        print "unexpected"
    }
    do {
        print t.get([])
    }
    catch err {
        print "caught"
    }
}
"#;

fn write_self_provider_tensor_package(dir: &Path) -> (PathBuf, PathBuf) {
    let package_root = dir.join("libhome").join("tensorlib");
    let src = package_root.join("src");
    fs::create_dir_all(&src).expect("create self-provider src");
    fs::write(
        package_root.join("faber.toml"),
        r#"
[package]
name = "tensorlib"
version = "1.0.0"
edition = "balbus"

[library]
provider = "tensorlib"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["clif"]

[locale]
locale = "en"
"#,
    )
    .expect("write self-provider faber.toml");
    fs::write(src.join("dtype.fab"), DTYPE_LIB).expect("write dtype.fab");
    fs::write(src.join("shape.fab"), SHAPE_LIB).expect("write shape.fab");
    fs::write(src.join("tensor.fab"), TENSOR_LIB).expect("write tensor.fab");
    let proba_path = src.join("tensor.proba");
    fs::write(&proba_path, TENSOR_PROBA).expect("write tensor.proba");
    (package_root, proba_path)
}

#[test]
fn gradus_nested_tensor_methods_cpu_jit() {
    let dir = crate::test_support::test_temp_dir("gradus-nested-tensor-cpu-jit");
    let (package_root, proba_path) = write_self_provider_tensor_package(dir.as_ref());
    let config = Config::default()
        .with_target(radix_module::codegen::Target::MirClif)
        .with_library_home(dir.join("libhome"));
    let mut package = crate::analyze::analyze_package_for_tests(
        &config,
        &package_root,
        None,
        &crate::test_support::test_analysis_seams(),
    )
    .unwrap_or_else(|diagnostics| {
        panic!("analyze self-provider nested tensor package: {diagnostics:?}")
    });
    let (root_id, _) = package
        .node_by_path(&proba_path)
        .expect("tensor.proba is an analyzed node");
    let root_id = root_id.clone();
    let included = package.imports.local_closure(std::iter::once(&root_id));
    package.nodes.retain(|id, _| included.contains(id));
    package.entry = Some(root_id.clone());
    package.roots = vec![root_id];

    let mut functions = Vec::new();
    for unit in package.nodes.values() {
        let is_proba = unit
            .path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext == "proba");
        if !is_proba {
            continue;
        }
        for item in &unit.analysis.hir.items {
            if let HirItemKind::Function(function) = &item.kind
                && unit.analysis.interner.resolve(function.name) == "prove_nested_tensor_methods"
            {
                functions.push((unit.path.clone(), item.def_id));
            }
        }
    }
    assert_eq!(
        functions.len(),
        1,
        "expected one prove_nested_tensor_methods case"
    );
    let case_key = functions[0].clone();
    let scope = TestPackageScope::for_program(&package, functions);

    with_linked_test_package_lowered_mir(
        package,
        &scope,
        &config,
        &crate::test_support::test_mir_seams(),
        |lowered, function_ids| {
            let entry_id = *function_ids
                .get(&case_key)
                .expect("linked test function id for prove_nested_tensor_methods");
            let session = faber_cli::package::CaseDeviceSession::Cpu {
                input: &package_root,
                lowered,
                workers: None,
                deterministic_kernels: false,
                providers_none: false,
                partitions: std::num::NonZeroU32::MIN,
            };
            let mut executor = faber_cli::package::JitCaseExecutor::new(
                |_| Some(entry_id),
                |entry| {
                    faber_cli::package::run_test_case(
                        &lowered.validated,
                        &lowered.interner,
                        entry,
                        &session,
                    )
                },
            );
            let case = proba::TestCase {
                def_id: case_key.1,
                name: "prove_nested_tensor_methods".to_owned(),
                suite_path: "tensor.proba".to_owned(),
                span: radix_module::lexer::Span::default(),
                modifiers: Vec::new(),
            };
            let attempt = proba::CaseExecutor::run_attempt(
                &mut executor,
                &case,
                Some(std::time::Duration::from_secs(120)),
            );
            assert!(
                matches!(attempt.verdict, proba::AttemptVerdict::Completed),
                "nested tensor methods CPU JIT attempt must complete: {attempt:?}"
            );
            assert_eq!(
                attempt.stdout,
                vec!["2", "1", "4", "1.0", "3.0", "caught"],
                "c.key().shape() must return [1, 4], t.get([0]) must return 1.0, c.key().get([2]) must return 3.0, and t.get([]) must raise TensorError"
            );
        },
    )
    .unwrap_or_else(|diagnostics| {
        panic!("self-provider nested tensor methods must link for CPU JIT: {diagnostics:?}")
    });
}
