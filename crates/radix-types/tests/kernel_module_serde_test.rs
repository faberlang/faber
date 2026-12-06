use radix_types::KernelModule;

#[test]
fn kernel_module_legacy_tags() {
    for (module, tag, name) in [
        (KernelModule::Filesystem, "Solum", "solum"),
        (KernelModule::Process, "Processus", "processus"),
        (KernelModule::Random, "Aleator", "aleator"),
        (KernelModule::Json, "Json", "json"),
        (KernelModule::Console, "Consolum", "consolum"),
        (KernelModule::Toml, "Toml", "toml"),
    ] {
        let json = format!("\"{tag}\"");
        assert_eq!(serde_json::to_string(&module).unwrap(), json);
        assert_eq!(serde_json::from_str::<KernelModule>(&json).unwrap(), module);
        assert_eq!(module.name(), name);
    }
}
