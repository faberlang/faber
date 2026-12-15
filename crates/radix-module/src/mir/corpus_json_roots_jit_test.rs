//! Exercise the JSON document roots fixture through the production CPU JIT.

#[test]
fn json_document_roots_run_on_clif_jit() {
    const CHILD: &str = "FABER_JSON_ROOTS_CHILD";
    let input =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus/behavior/json-document-roots/main.fab");
    if std::env::var_os(CHILD).is_some() {
        use faber_cli::package::{self, DeviceChoice, HostRunRouting, KernelPolicy, mir::CpuDeviceShape};
        package::register_clif_runtime();
        let kernel = KernelPolicy::default();
        let (config, pack) =
            package::config_with_locale(crate::Target::MirClif, &input, None, None).expect("locale configuration");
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
        .args(["json_document_roots_run_on_clif_jit", "--nocapture"])
        .env(CHILD, "1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("json-document-roots ok"));
}
