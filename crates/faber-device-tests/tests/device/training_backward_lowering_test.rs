//! The training rungs that carry `@ radix backward` companions lower through the package route the
//! clif-jit device pass uses: the interpreted/bound preparation, which resolves the executed lane
//! target, links library bodies, and installs the AIR-derived backward companions. Each case is
//! prepared with its declared CLI argument, and the primal-to-companion relations the backward
//! units call must be installed.

use std::path::{Path, PathBuf};

/// The corpus package directory at `case`, or the retained in-tree fixture directory when `case`
/// is one.
fn case(case: &str) -> PathBuf {
    if case.starts_with("tests/fixtures/") {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/faber")
            .join(case)
    } else {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../corpus")
            .join(case)
    }
}

/// Lower `case` through the production package route with its declared CLI arguments.
///
/// Returns how many primal-to-companion relations a successful preparation installed. A refusal
/// returns its diagnostics, which is the regression this case pins.
fn lower(case_name: &str, argumenta: &[&str]) -> Result<usize, Vec<radix::module::Diagnostic>> {
    let directory = case(case_name);
    // A retained single-file fixture enters through its `main.fab`; a package directory through
    // its manifest.
    let entry = if directory.join("faber.toml").is_file() {
        directory
    } else {
        directory.join("main.fab")
    };
    let (config, _pack) = crate::package::config_with_locale(
        radix::module::codegen::Target::HirTypeScript,
        &entry,
        None,
        None,
    )
    .expect("the case resolves its locale");
    let mut host = radix::module::mir::StdioHost::with_argumenta(
        argumenta.iter().copied().map(String::from).collect(),
    );
    radix::program::mir::with_interpreted_bound_package_mir_with_timing(
        &config,
        &entry,
        &mut host,
        &crate::package::mir::faber_mir_seams(),
        |lowered, _validated, _exit_code, _host, _timing| Ok(lowered.companions.iter().count()),
    )
}

#[test]
fn the_training_backward_rungs_install_their_companions() {
    // The `@ radix backward` training rungs retained in tree: the four compact kir-split AD
    // fixtures (the RMS-norm rung regressed at the package MIR boundary), the gt13 adjoint
    // fixture, whose `norma:kernel` import resolves from the embedded fallback, and the
    // composed and looped backward cases under `corpus/device/`.
    let rungs: [(&str, &[&str]); 9] = [
        ("tests/fixtures/kir-split/embedding-backward-ad", &["1"]),
        ("tests/fixtures/kir-split/rope-backward-ad", &["2"]),
        ("tests/fixtures/kir-split/rmsnorm-backward-ad", &["2"]),
        ("tests/fixtures/kir-split/softmax-backward-ad", &["2"]),
        ("device/gt13-adjoint-numeric", &[]),
        ("device/companion-scalar-mean-vjp", &[]),
        ("device/companion-repeated-reduction-vjp", &[]),
        ("device/companion-rms-mlp-vjp", &[]),
        ("device/training-looped-shared-weight", &[]),
    ];
    for (name, argumenta) in rungs {
        let companions = lower(name, argumenta).unwrap_or_else(|errors| {
            panic!("{name} refused at package MIR preparation: {errors:?}")
        });
        assert!(
            companions > 0,
            "{name} must install the primal-to-companion relations its backward units call"
        );
    }
}
