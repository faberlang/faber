use super::*;

#[test]
fn github_spec_parses_existing_forms_and_rejects_scoped_prefix() {
    let basic = GithubSpec::parse("faberlang/gradus").expect("owner/repo");
    assert_eq!(basic.owner, "faberlang");
    assert_eq!(basic.repo, "gradus");
    assert_eq!(basic.member, None);
    assert_eq!(basic.reference, None);

    let prefixed = GithubSpec::parse("github:faberlang/faber-emit/rust@v1.0.0").expect("prefixed");
    assert_eq!(prefixed.owner, "faberlang");
    assert_eq!(prefixed.repo, "faber-emit");
    assert_eq!(prefixed.member.as_deref(), Some("rust"));
    assert_eq!(prefixed.reference.as_deref(), Some("v1.0.0"));

    assert!(
        GithubSpec::parse("@faberlang/faber-emit-rust").is_err(),
        "scoped syntax belongs to ScopedSpec, not GithubSpec"
    );
    let scoped = ScopedSpec::parse("@faberlang/faber-emit-rust@1.0.0").expect("re-exported");
    assert_eq!(scoped.owner, "faberlang");
    assert_eq!(scoped.package, "faber-emit-rust");
}

#[test]
fn resolve_and_install_preserves_shorthand_fallback_order() {
    let mut visited = Vec::new();
    resolve_and_install("rust", |spec| {
        visited.push(format!(
            "{}/{}{}",
            spec.owner,
            spec.repo,
            spec.member
                .as_ref()
                .map(|m| format!("/{m}"))
                .unwrap_or_default()
        ));
        if visited.len() < 2 {
            return Err("GitHub request failed (HTTP 404)".to_owned());
        }
        Ok(())
    })
    .expect("second candidate succeeds");
    assert_eq!(
        visited,
        vec!["faberlang/faber-emit/rust", "faberlang/faber-emit-rust"]
    );
}

#[test]
fn github_install_reads_git_commit_header_before_workspace_root() {
    let sha = "0123456789abcdef0123456789abcdef01234567";
    let gzip = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    let mut archive = tar::Builder::new(gzip);
    let comment = format!("52 comment={sha}\n");
    for (path, kind, body) in [
        (
            "pax_global_header",
            tar::EntryType::XGlobalHeader,
            comment.as_bytes(),
        ),
        (
            "repo/python/faber.toml",
            tar::EntryType::Regular,
            b"[package]".as_slice(),
        ),
    ] {
        let mut header = tar::Header::new_gnu();
        header.set_entry_type(kind);
        header.set_size(body.len() as u64);
        header.set_mode(0o644);
        header.set_cksum();
        archive.append_data(&mut header, path, body).unwrap();
    }
    let bytes = archive.into_inner().unwrap().finish().unwrap();
    let dest = tempfile::tempdir().unwrap();
    unpack(&bytes, dest.path(), sha).unwrap();
    assert_eq!(
        std::fs::read(dest.path().join("source/python/faber.toml")).unwrap(),
        b"[package]"
    );
    assert!(!dest.path().join("source/pax_global_header").exists());

    let other = tempfile::tempdir().unwrap();
    assert!(unpack(&bytes, other.path(), &"a".repeat(40)).is_err());
    assert!(!other.path().join("source/python/faber.toml").exists());
}
