//! An indexed list element (`mut sess.full_kv.keys[idx]` and
//! `mut store.slots[idx].value`) is a typed generic call argument.
//!
//! Cross-module package generic instantiation (`package_instantiate`) must
//! follow `Index` and `ProvenIndex` projections through `index_projection_result_ty`
//! alongside `Field` projections; without it, passing an indexed `list<tensor>`
//! element to an imported size-generic kernel leaves the kernel's size
//! parameters unbound (`generic call signature has unresolved type parameter`).

use super::*;

const DS_LIB: &str = r#"+++
locale = "en"
+++
@ public
kernel kv_write_row<size C, size K>(tensor<f32, [K]> row, mut tensor<f32, [C, K]> cache, i32 pos) → void {
    for from row at [j] thread lane let v {
        if pos ≽ 0 and pos ≺ C {
            cache[[pos, j]] ← v
        }
    }
}

@ public
kernel scale_vec<size N>(tensor<f32, [N]> src, mut tensor<f32, [N]> dst) → void {
    for from src at [i] thread lane let v {
        dst[[i]] ← v * 2.0
    }
}
"#;

const MAIN: &str = r#"+++
locale = "en"
+++
import from "dslib:ds" ds

class Inner<size C, size K> {
    mut list<tensor<f32, [C, K]>> keys
}

class Session<size C, size K> {
    mut Inner<size C, size K> full_kv
}

class Slot<size N> {
    mut tensor<f32, [N]> value
}

class Store<size N> {
    mut list<Slot<size N>> slots
}

fn write_kv<size C, size K>(mut Session<size C, size K> sess, signed idx, tensor<f32, [K]> k, i32 pos) → void {
    ds.kv_write_row(k, mut sess.full_kv.keys[idx], pos)
}

fn write_slot<size N>(tensor<f32, [N]> src, mut Store<size N> store, signed idx) → void {
    ds.scale_vec(src, mut store.slots[idx].value)
}

main {
    mut tensor<f32, [3]> k ← tf32[3] {}
    for exclusive 3 let i {
        k[[i]] ← (i + 1) ↦ f32
    }
    let tf32[2, 3] k0 ← tf32[2, 3] {}
    let tf32[2, 3] k1 ← tf32[2, 3] {}
    mut Session<size 2, size 3> sess ← Session<size 2, size 3> {
        full_kv = Inner<size 2, size 3> { keys = [k0, k1] }
    }
    write_kv<size 2, size 3>(mut sess, 1, k, 1 ↦ i32)

    let tf32[3] s0 ← tf32[3] {}
    mut Store<size 3> store ← Store<size 3> {
        slots = [Slot<size 3> { value = s0 }]
    }
    write_slot<size 3>(k, mut store, 0)
    print "§ §"(sess.full_kv.keys[1][[1, 2]], store.slots[0].value[[2]])
}
"#;

fn write_package(dir: &Path) -> PathBuf {
    let src = dir.join("src");
    let library_root = dir.join("libhome").join("dslib");
    fs::create_dir_all(&src).expect("create package src");
    fs::create_dir_all(library_root.join("src")).expect("create library src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "indexed-argument"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"

[dependencies]
dslib = "1.0.0"
"#,
    )
    .expect("write faber.toml");
    let library_display = library_root.display();
    let lock = format!(
        "[[package]]\nname = \"dslib\"\nversion = \"1.0.0\"\nsource = \"path:{library_display}\"\npackage_root = \"{library_display}\"\nkind = \"source\"\ntarget_language = \"\"\ntarget_triple = \"\"\ntarget_manifest = \"\"\ninterface_root = \"{library_display}/src\"\nartifact = \"\"\ncrate = \"\"\nrustc = \"\"\n"
    );
    fs::write(dir.join("faber.lock"), lock).expect("write faber.lock");
    fs::write(library_root.join("src/ds.fab"), DS_LIB).expect("write library module");
    fs::write(src.join("main.fab"), MAIN).expect("write main.fab");
    src.join("main.fab")
}

#[test]
fn indexed_list_kernel_arguments_bind_imported_generic_witnesses() {
    let dir = crate::test_support::test_temp_dir("indexed-argument");
    let entry = write_package(dir.as_ref());
    let config = Config::default().with_library_home(dir.join("libhome"));

    with_interpreted_lowered_package_mir(
        &config,
        &entry,
        &crate::test_support::test_mir_seams(),
        |lowered| {
            let program = lowered.validated.program();
            let monomorphized_names = lowered
                .monomorphizations
                .iter()
                .filter_map(|mono| {
                    let function = program
                        .functions
                        .iter()
                        .find(|function| function.id == mono.function)?;
                    function
                        .name
                        .map(|name| lowered.interner.resolve(name).to_owned())
                })
                .collect::<Vec<_>>();
            assert!(
                monomorphized_names.iter().any(|name| name == "write_kv"),
                "write_kv must have a specialization among monomorphizations: {monomorphized_names:?}"
            );
            assert!(
                monomorphized_names.iter().any(|name| name == "write_slot"),
                "write_slot must have a specialization among monomorphizations: {monomorphized_names:?}"
            );
            assert!(
                monomorphized_names
                    .iter()
                    .any(|name| name == "kv_write_row"),
                "kv_write_row must appear among monomorphizations: {monomorphized_names:?}"
            );
            assert!(
                monomorphized_names.iter().any(|name| name == "scale_vec"),
                "scale_vec must appear among monomorphizations: {monomorphized_names:?}"
            );
        },
    )
    .unwrap_or_else(|errors| panic!("package MIR must link, got {errors:?}"));
}
