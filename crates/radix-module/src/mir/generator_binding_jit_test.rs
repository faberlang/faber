//! Ordered producer effects through the production CPU JIT.

#[test]
fn generator_binding_effect_order_on_clif_jit() {
    const CHILD: &str = "FABER_GENERATOR_BINDING_CHILD";
    const CASE: &str = "corpus/behavior/lazy-cursor/bound-versus-direct-effects/main.fab";
    if std::env::var_os(CHILD).is_some() {
        use faber_cli::package::{self, DeviceChoice, HostRunRouting, KernelPolicy, mir::CpuDeviceShape};
        let input = std::path::PathBuf::from(format!("{}/../../{CASE}", env!("CARGO_MANIFEST_DIR")));
        package::register_clif_runtime();
        let kernel = KernelPolicy::default();
        let (config, pack) =
            package::config_with_locale(crate::Target::MirClif, &input, None, None).expect("fixture configuration");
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
        panic!("JIT returned without executing");
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "mir::generator_binding_jit_test::generator_binding_effect_order_on_clif_jit",
            "--exact",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .expect("JIT child");
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let stdout = String::from_utf8_lossy(&output.stdout);
    let actual = stdout
        .lines()
        .filter(|line| {
            !line.is_empty()
                && !line.starts_with("running ")
                && !line.starts_with("test ")
                && !line.starts_with("test result:")
        })
        .collect::<Vec<_>>()
        .join("\n");
    let fixture = include_str!("../../../../corpus/behavior/lazy-cursor/bound-versus-direct-effects/main.fab");
    let expected = fixture.split_once("+++ text stdout\n").unwrap().1.trim();
    assert_eq!(actual, expected);
}
