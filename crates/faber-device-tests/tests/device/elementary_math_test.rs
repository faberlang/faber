//! Source-to-device elementary math: each fixture has exactly one method.
use super::super::device_kernels::inspect;
use radix::module::{codegen::Target, driver::Config};

#[test]
fn elementary_math_device_cells() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("main.fab");
    let config = Config::default().with_target(Target::MirClif);
    for method in ["exp2", "log2", "expm1", "log1p", "hypot"] {
        let arg = if method == "hypot" { "src2[[i]]" } else { "" };
        let source = format!(
            "@ public\nkernel probe(tf32[3] src, tf32[3] src2, mut tf32[3] dst) → void {{ for from src at [i] thread lane let v {{ dst[[i]] ← v.{method}({arg}) }} }}\nmain {{ let tf32[3] src ← tf32[3] {{}} let tf32[3] src2 ← tf32[3] {{}} mut tf32[3] dst ← tf32[3] {{}} probe(src, src2, mut dst) }}\n"
        );
        std::fs::write(&path, source).unwrap();
        let dump = inspect(&config, &path).unwrap_or_else(|d| panic!("{method}: {d:?}"));
        for target in ["cranelift", "metal", "nvptx-sm80"] {
            let padded = format!("\n{dump}");
            let section = padded
                .split("\ntarget ")
                .find(|s| s.starts_with(&format!("{target}\n")))
                .unwrap_or_else(|| panic!("{method} {target}: {dump}"));
            assert!(
                section.contains("\nkernel k0\n"),
                "{method} {target}: {section}"
            );
            if method == "expm1" || method == "log1p" {
                assert!(
                    section
                        .lines()
                        .any(|line| line.starts_with("KIR refused k0:")
                            && line.contains(&format!("`{method}`"))),
                    "{method} {target}: {section}"
                );
            } else if method == "hypot" && target != "cranelift" {
                assert!(
                    section.lines().any(|line| line
                        .starts_with(&format!("printer refused {target}:"))
                        && line.contains("hypot")),
                    "{method} {target}: {section}"
                );
            } else {
                assert!(!section.contains("refused"), "{method} {target}: {section}");
                let product = match target {
                    "cranelift" => "function u0:0(",
                    "metal" => "kernel void kir_k0(",
                    _ => ".visible .entry kir_k0(",
                };
                assert!(
                    section.contains("launch kir_k0") && section.contains(product),
                    "{method} {target}: {section}"
                );
            }
        }
    }
}

#[test]
fn elementary_math_tensor_device_cells() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("main.fab");
    let config = Config::default().with_target(Target::MirClif);
    for method in ["exp2", "log2", "expm1", "log1p", "hypot"] {
        let arg = if method == "hypot" { "y" } else { "" };
        std::fs::write(&path, format!("@ public\nkernel probe(tf32[3] x, tf32[3] y) → tf32[3] {{ return x.{method}({arg}) }}\nmain {{ let tf32[3] x ← tf32[3] {{}} let tf32[3] y ← tf32[3] {{}} let tf32[3] z ← probe(x, y) print z.flatten() }}\n")).unwrap();
        let diagnostics =
            inspect(&config, &path).expect_err("unplanned tensor operation must be refused");
        assert!(
            diagnostics
                .iter()
                .any(|d| d.args.iter().any(|a| a.name == "detail"
                    && a.value
                        .contains(&format!("collection op `{method}` has no kernel plan")))),
            "{method}: {diagnostics:?}"
        );
        std::fs::write(&path, format!("@ public\nkernel probe(tf32[3] x, tf32[3] y, mut tf32[3] dst) → void {{ dst ⇇ x.{method}({arg}) }}\nmain {{ let tf32[3] x ← tf32[3] {{}} let tf32[3] y ← tf32[3] {{}} mut tf32[3] dst ← tf32[3] {{}} probe(x, y, mut dst) print dst.flatten() }}\n")).unwrap();
        let dump = inspect(&config, &path).unwrap_or_else(|d| panic!("{method}: {d:?}"));
        for target in ["cranelift", "metal", "nvptx-sm80"] {
            let padded = format!("\n{dump}");
            let section = padded
                .split("\ntarget ")
                .find(|s| s.starts_with(&format!("{target}\n")))
                .unwrap_or_else(|| panic!("{method} {target}: {dump}"));
            assert!(
                section.contains("\nkernel k0\n"),
                "{method} {target}: {section}"
            );
            assert!(
                section
                    .lines()
                    .any(|line| line.starts_with("KIR refused k0:")
                        && line.contains(&format!("`{method}`"))),
                "{method} {target}: {section}"
            );
        }
    }
}
