//! `d64 ↔ inf` conversions execute through the d64 rules on the Cranelift JIT.
//!
//! `d64 → inf` is the integer reduction and names its rounding (`via half_even`);
//! `inf → d64` is range-checked and falls back on a value the carrier cannot hold.
//! The two comparisons keep an integer peer beside a decimal as exact
//! cross-family operands, so the expected `200` and `1.5` results are not a
//! decimal-to-decimal join.

use super::*;
use crate::codegen::Target;
use crate::driver::{Config, ModuleCompileRequest, Session};

fn la_config() -> Config {
    Config::default().with_latin_locale()
}

/// The case program: a reduction, a range-checked store that fits, and one that
/// falls back to its recovery value.
const SOURCE: &str = "
incipit {
    sit d64 d ← 12.75
    sit inf mid ← 200
    sit inf big ← 18446744073709551616
    adfirma (d ↦ inf via half_even ⊥ 0) ≡ 13
    adfirma (mid ↦ d64 ⊥ 0.0) ≅ 200
    adfirma (big ↦ d64 ⊥ 1.5) ≅ 1.5
}
";

#[cfg(feature = "mir-clif")]
#[test]
fn d64_inf_conversions_execute_clif_jit() {
    const CHILD: &str = "RADIX_D64_INF_CONVERSION_CHILD";
    if std::env::var_os(CHILD).is_some() {
        faber_cli::package::register_clif_runtime();
        let session = Session::new(
            la_config()
                .with_target(Target::MirClif)
                .with_dev_locale_root()
                .with_clif_engine(crate::ClifEngine::Jit(crate::installed_clif_runtime().unwrap().clone())),
        );
        let result = crate::driver::compile(&session, "test.fab", SOURCE, ModuleCompileRequest::default());
        assert!(result.success(), "{:?}", result.diagnostics);
        let Some(crate::Output::ClifJit(output)) = result.output else {
            panic!("no JIT image")
        };
        match faber_cli::package::run_image_or_refuse(|| Ok(output.program)) {}
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "mir::inf_d64_conversion_test::d64_inf_conversions_execute_clif_jit",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "the d64↔inf conversions failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}
