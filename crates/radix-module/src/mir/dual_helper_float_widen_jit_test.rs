//! Issue #12561: end-to-end execution proving a regular `fn` helper called from both host
//! code and a `kernel` keeps host `f64` widening for host callers and per-op declared-width
//! `f32` rounding for kernel callers (including transitive helper chains).

#[cfg(feature = "mir-clif")]
#[test]
fn dual_called_helper_keeps_host_f64_widening_and_device_f32_rounding_clif_jit() {
    use std::io::Write;
    use std::process::Command;

    use faber_cli::package::{self, DeviceChoice, HostRunRouting, KernelPolicy, mir::CpuDeviceShape};

    use crate::Target;
    use crate::driver::normalize_section_text;

    const CHILD: &str = "FABER_DUAL_HELPER_FLOAT_WIDEN_CHILD";
    const OUTPUT_START: &str = "-- program stdout --\n";

    let source = r#"+++
locale = "en"
+++
import from "norma:console"

fn shared(f32 hi) → f32 ∴ (hi * hi) / hi
fn cancel(f32 a, f32 b) → f32 ∴ (a + b) - a
fn inner(f32 hi) → f32 ∴ (hi * hi) / hi
fn outer(f32 hi) → f32 ∴ inner(hi)

@ public
kernel k_shared(tf32[1] xs, mut tf32[1] o) → void {
    for from xs at [i] thread lane let x { o[[i]] ← shared(x) }
}

@ public
kernel k_cancel(tf32[1] a, tf32[1] b, mut tf32[1] o) → void {
    for from a with b at [i] thread lane let av with bv { o[[i]] ← cancel(av, bv) }
}

@ public
kernel k_chain(tf32[1] xs, mut tf32[1] o) → void {
    for from xs at [i] thread lane let x { o[[i]] ← outer(x) }
}

main {
    let f32 hi ← 1.0e20
    let tf32[1] xs ↤ [hi]

    mut tf32[1] o_shared ← tf32[1] {}
    k_shared(xs, mut o_shared)
    let f32 host_shared ← shared(hi)
    let f32 dev_shared ← o_shared[[0]]
    console.out ⇇ "shared:§,§,§,§\n"(host_shared.finite(), host_shared ↦ b32, dev_shared.infinite(), dev_shared ↦ b32)

    let f32 big ← 16777216.0
    let f32 one ← 1.0
    let tf32[1] ta ↤ [big]
    let tf32[1] tb ↤ [one]
    mut tf32[1] o_cancel ← tf32[1] {}
    k_cancel(ta, tb, mut o_cancel)
    let f32 host_cancel ← cancel(big, one)
    let f32 dev_cancel ← o_cancel[[0]]
    console.out ⇇ "cancel:§,§\n"(host_cancel ↦ b32, dev_cancel ↦ b32)

    mut tf32[1] o_chain ← tf32[1] {}
    k_chain(xs, mut o_chain)
    let f32 host_chain ← outer(hi)
    let f32 dev_chain ← o_chain[[0]]
    console.out ⇇ "chain:§,§,§,§\n"(host_chain.finite(), host_chain ↦ b32, dev_chain.infinite(), dev_chain ↦ b32)
}
"#;

    if let Ok(path) = std::env::var(CHILD) {
        let input = std::path::PathBuf::from(path);
        package::register_clif_runtime();
        let kernel = KernelPolicy::default();
        let (config, pack) = package::config_with_locale(Target::MirClif, &input, None, None).unwrap();
        print!("{OUTPUT_START}");
        std::io::stdout().flush().unwrap();
        package::cmd_run_clif_jit(
            &input,
            None,
            None,
            kernel,
            Some((kernel.apply(config, Some(&input)), pack)),
            DeviceChoice::Cpu.selection(),
            CpuDeviceShape::default(),
            false,
            HostRunRouting::default(),
            &[],
            None,
            Default::default(),
        );
        panic!("CLIF JIT returned without executing {}", input.display());
    }

    let dir = tempfile::tempdir().expect("tempdir");
    let file = dir.path().join("dual_helper_float_widen.fab");
    std::fs::write(&file, source).expect("write source");

    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "mir::dual_helper_float_widen_jit_test::dual_called_helper_keeps_host_f64_widening_and_device_f32_rounding_clif_jit",
            "--nocapture",
        ])
        .env(CHILD, &file)
        .output()
        .expect("spawn child test");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "CLIF JIT failed: {stderr}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let actual = normalize_section_text(
        stdout
            .split_once(OUTPUT_START)
            .map(|(_, body)| body)
            .unwrap_or_else(|| panic!("missing output marker:\n{stdout}")),
    );
    let expected_1e20 = format!("{:#010x}", 1.0e20_f32.to_bits());
    let expected_inf = format!("{:#010x}", f32::INFINITY.to_bits());
    let expected_one = format!("{:#010x}", 1.0_f32.to_bits());
    let expected_zero = format!("{:#010x}", 0.0_f32.to_bits());
    let expected = normalize_section_text(&format!(
        "shared:true,{expected_1e20},true,{expected_inf}\n\
         cancel:{expected_one},{expected_zero}\n\
         chain:true,{expected_1e20},true,{expected_inf}\n"
    ));
    assert_eq!(actual, expected, "CLIF JIT stdout mismatch");
}
