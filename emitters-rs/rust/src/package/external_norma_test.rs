use super::*;

#[test]
fn carried_builtin_lookup_accepts_authored_faber_spelling() {
    let mut provider = EmitterProvider {
        binding: "proto".into(),
        selective: false,
        provider: "norma".into(),
        module: vec!["emitter".into(), "protocol".into()],
        visibility: "private".into(),
    };
    let keys = crate::package::provider_lookup_keys(&provider);
    assert_eq!(keys[0], "norma:emitter:protocol");
    assert_eq!(keys[1], "norma:emitter/protocol");
    assert!(keys.iter().any(|key| key == "faber:emitter/protocol"));

    provider.provider = "other".into();
    assert!(
        crate::package::provider_lookup_keys(&provider)
            .iter()
            .all(|key| !key.starts_with("faber:"))
    );
}

fn mount(output: &[&str], provider: &str, canonical: &[&str]) -> Mount {
    Mount {
        output: output.iter().map(|s| (*s).to_owned()).collect(),
        provider: provider.to_owned(),
        canonical: canonical.iter().map(|s| (*s).to_owned()).collect(),
    }
}

#[test]
fn external_norma_preserves_canonical_console_and_nested_paths() {
    let mounts = [
        mount(&["__faber_compat_console_0"], "norma", &["console"]),
        mount(&["http"], "norma", &["http"]),
        mount(&["http", "client"], "norma", &["http", "client"]),
        mount(&["other"], "other", &["other"]),
    ];
    let plan = validate_mounts(&mounts, &[]).expect("compatible mounts");
    assert_eq!(
        plan.get(&vec!["__faber_compat_console_0".to_owned()]),
        Some(&vec!["console".to_owned()])
    );
    assert_eq!(
        plan.get(&vec!["http".to_owned(), "client".to_owned()]),
        Some(&vec!["http".to_owned(), "client".to_owned()])
    );
    assert!(!plan.contains_key(&vec!["other".to_owned()]));
}

#[test]
fn external_norma_refuses_local_and_foreign_provider_conflicts() {
    let norma = mount(&["value"], "norma", &["value"]);
    assert!(validate_mounts(&[norma.clone()], &[vec!["value".to_owned()]]).is_err());
    let foreign = mount(&["value"], "another", &["value"]);
    assert!(validate_mounts(&[norma.clone(), foreign], &[]).is_err());
    let foreign_child = mount(&["value", "child"], "another", &["value", "child"]);
    assert!(validate_mounts(&[norma, foreign_child], &[]).is_err());
}

#[test]
fn external_norma_canonicalizes_faber_alias_provider_mounts() {
    let direct = mount(&["value"], "norma", &["value"]);
    let transitive_alias = mount(&["value"], "faber", &["value"]);
    let plan = validate_mounts(&[direct, transitive_alias.clone()], &[])
        .expect("faber:* alias shares canonical Norma identity");
    assert_eq!(
        plan.get(&vec!["value".to_owned()]),
        Some(&vec!["value".to_owned()])
    );

    // A real foreign provider still conflicts against a faber:* mount.
    let foreign = mount(&["value"], "another", &["value"]);
    assert!(validate_mounts(&[transitive_alias, foreign], &[]).is_err());
}
