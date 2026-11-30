//! A grouped reduction in a kernel from a package-local module keeps its
//! declared types through the module merge.
//!
//! A reduction declares its term, grouped result element and key types beside
//! the call. When an imported unit's MIR joins the entry, every semantic type
//! id moves into the entry's table; these did not, so the merged reduction
//! named source-local ids (the key read as an unrelated entry struct) and
//! every route refused the kernel: "filum group key helper result is not
//! integer". The entry imports `norma:fs` so its type table grows apart from
//! the module's; with tables that happen to agree, a missed rewrite is
//! invisible.

use super::*;
use radix_types::{NumericWidth, Primitive, Type};

const REDUCE_MODULE: &str = r#"+++
locale = "en"
+++
kernel standing(f32 h) → f32 {
    if h ≼ 0.0 then return 0.0
    return h
}

@ public
kernel by_code<size H, size W>(tensor<f32, [H, W]> x, tensor<u8, [H, W]> codes, mut tensor<f32, [256]> buckets) → void {
    buckets ⇇ reduce via sum from x at [i, j] per [codes[[i, j]]] thread lane let v {
        return standing(v)
    }
}
"#;

const MAIN: &str = r#"+++
locale = "en"
+++
import from "norma:fs" fs
import from "./red" red

main {
    print fs.exists("/nonexistent")
    let size H ← 3
    let size W ← 4
    let tensor<f32, [H, W]> x ← tf32[H, W] {}
    let tensor<u8, [H, W]> codes ← tensor<u8, [H, W]> {}
    mut tensor<f32, [256]> buckets ← tf32[256] {}
    red.by_code(x, codes, mut buckets)
    print buckets[[0]]
}
"#;

fn write_package(dir: &Path) -> PathBuf {
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create package src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "imported-grouped-reduction"
version = "1.0.0"
edition = "2026"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("write faber.toml");
    fs::write(src.join("red.fab"), REDUCE_MODULE).expect("write red.fab");
    fs::write(src.join("main.fab"), MAIN).expect("write main.fab");
    src.join("main.fab")
}

#[test]
fn imported_grouped_reduction_keeps_its_declared_types_after_the_merge() {
    let dir = crate::test_support::test_temp_dir("imported-grouped-reduction");
    let entry = write_package(dir.as_ref());
    let checked = with_interpreted_lowered_package_mir(
        &Config::default(),
        &entry,
        &crate::test_support::test_mir_seams(),
        |lowered| {
            let types = lowered.validated.validation().types.as_table();
            let mut reductions = 0;
            for function in &lowered.validated.program().functions {
                for statement in function.blocks.iter().flat_map(|block| &block.statements) {
                    let radix_mir::MirStatementKind::RuntimeCall { call, .. } = &statement.kind
                    else {
                        continue;
                    };
                    let radix_mir::MirIntrinsic::FilumReduce(reduction) = &call.intrinsic else {
                        continue;
                    };
                    let Some(group) = &reduction.group else {
                        continue;
                    };
                    reductions += 1;
                    assert!(
                        matches!(
                            types.get(reduction.term_ty.semantic_id()),
                            Type::SizedNumeric(Primitive::Fractus, NumericWidth::F32)
                        ),
                        "term type {:?}",
                        types.get(reduction.term_ty.semantic_id())
                    );
                    assert!(
                        matches!(
                            types.get(group.result_element_ty.semantic_id()),
                            Type::SizedNumeric(Primitive::Fractus, NumericWidth::F32)
                        ),
                        "result element type {:?}",
                        types.get(group.result_element_ty.semantic_id())
                    );
                    for key in &group.keys {
                        assert!(
                            matches!(
                                types.get(key.key_ty.semantic_id()),
                                Type::SizedNumeric(Primitive::Numerus, NumericWidth::U8)
                            ),
                            "key type {:?}",
                            types.get(key.key_ty.semantic_id())
                        );
                    }
                }
            }
            reductions
        },
    )
    .unwrap_or_else(|errors| panic!("package MIR must link, got {errors:?}"));
    assert!(
        checked > 0,
        "the imported grouped reduction must reach the merged program"
    );
}
