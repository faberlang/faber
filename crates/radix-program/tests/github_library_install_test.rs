//! GitHub source package resolution without live services.
use faber_cli::package::{
    github_install::{GithubSpec, download_using, select_token},
    local_install,
};

fn archive(files: &[(&str, &[u8], u8)]) -> Vec<u8> {
    let mut tar = Vec::new();
    for (name, content, kind) in files {
        let mut h = [0u8; 512];
        h[..name.len()].copy_from_slice(name.as_bytes());
        h[100..108].copy_from_slice(b"0000644\0");
        h[108..116].copy_from_slice(b"0000000\0");
        h[116..124].copy_from_slice(b"0000000\0");
        h[124..136].copy_from_slice(format!("{:011o}\0", content.len()).as_bytes());
        h[136..148].copy_from_slice(b"00000000000\0");
        h[148..156].fill(b' ');
        h[156] = *kind;
        h[257..263].copy_from_slice(b"ustar\0");
        h[263..265].copy_from_slice(b"00");
        let sum: u32 = h.iter().map(|b| *b as u32).sum();
        h[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
        tar.extend_from_slice(&h);
        tar.extend_from_slice(content);
        tar.resize(tar.len().div_ceil(512) * 512, 0);
    }
    tar.resize(tar.len() + 1024, 0);
    // gzip with uncompressed DEFLATE blocks, so the fixture needs no compression crate.
    let mut gz = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 255];
    for (i, block) in tar.chunks(65535).enumerate() {
        gz.push(if (i + 1) * 65535 >= tar.len() { 1 } else { 0 });
        let n = block.len() as u16;
        gz.extend_from_slice(&n.to_le_bytes());
        gz.extend_from_slice(&(!n).to_le_bytes());
        gz.extend_from_slice(block);
    }
    let mut crc = !0u32;
    for &b in &tar {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb88320 & 0u32.wrapping_sub(crc & 1));
        }
    }
    gz.extend_from_slice(&(!crc).to_le_bytes());
    gz.extend_from_slice(&(tar.len() as u32).to_le_bytes());
    gz
}

fn fetch(
    spec: &GithubSpec,
    bytes: Vec<u8>,
) -> Result<(tempfile::TempDir, std::path::PathBuf, String), String> {
    let mut calls = 0;
    let result = download_using(spec, |url| {
        calls += 1;
        assert!(url.starts_with("https://api.github.com/repos/owner/repo/"));
        if calls == 1 {
            Ok(format!("{{\"sha\":\"{}\"}}", "a".repeat(40)).into_bytes())
        } else {
            assert!(url.ends_with(&format!("/tarball/{}", "a".repeat(40))));
            Ok(bytes.clone())
        }
    });
    assert_eq!(calls, 2);
    result
}

#[cfg(unix)]
#[test]
fn github_member_snapshot_uses_declared_workspace_and_commit() {
    let spec = GithubSpec::parse("github:owner/repo/demo@v1").unwrap();
    let bytes = archive(&[
        ("repo-sha/faber.toml", b"[workspace]\nmembers = [\"demo\"]\n", b'0'),
        ("repo-sha/demo/faber.toml", b"[package]\nname = \"demo\"\nversion = \"1.0.0\"\n[library]\nprovider = \"demo\"\n[build]\nkind = \"lib\"\ntargets = [\"clif\"]\n", b'0'),
        ("repo-sha/demo/src/hello.fab", b"@ public\nfn hello() \xe2\x86\x92 int {\n return 1\n}\n", b'0'),
    ]);
    let (_temp, selected, sha) = fetch(&spec, bytes.clone()).unwrap();
    assert_eq!(sha, "a".repeat(40));
    let home = tempfile::tempdir().unwrap();
    let request = |url: &str| {
        if url.contains("/commits/") {
            Ok(format!("{{\"sha\":\"{}\"}}", "a".repeat(40)).into_bytes())
        } else {
            Ok(bytes.clone())
        }
    };
    local_install::install_github_using(home.path(), &spec, request).unwrap();
    assert!(home.path().join("libraries/demo/src/hello.fab").is_file());
    assert!(selected.join("src/hello.fab").is_file());
    assert!(
        local_install::list(home.path()).unwrap()[0]
            .source
            .to_str()
            .unwrap()
            .contains("owner/repo/demo@v1")
    );
    local_install::update_github_using(home.path(), "demo", request).unwrap();
    local_install::remove(home.path(), "demo").unwrap();
}

#[test]
fn github_rejects_unsafe_archives_and_undeclared_members() {
    let spec = GithubSpec::parse("owner/repo").unwrap();
    assert!(fetch(&spec, archive(&[("repo/../../escape", b"x", b'0')])).is_err());
    assert!(fetch(&spec, archive(&[("repo/link", b"", b'2')])).is_err());
    assert!(
        fetch(
            &spec,
            archive(&[("repo/a", b"a", b'0'), ("repo/a", b"b", b'0')])
        )
        .is_err()
    );
    let mut corrupt = archive(&[("repo/a", b"a", b'0')]);
    let end = corrupt.len();
    corrupt[end - 8] ^= 1;
    assert!(fetch(&spec, corrupt).is_err());
    let member = GithubSpec::parse("owner/repo/absent").unwrap();
    assert!(
        fetch(
            &member,
            archive(&[("repo/faber.toml", b"[workspace]\nmembers = []\n", b'0')])
        )
        .is_err()
    );
}

#[test]
fn github_spec_and_token_precedence_are_strict() {
    let spec = GithubSpec::parse("owner/repo/member@release/v1").unwrap();
    assert_eq!(spec.reference.as_deref(), Some("release/v1"));
    for s in [
        "owner/../member",
        "owner/repo@",
        "owner/repo@x?access_token=secret",
        "owner/repo/../escape",
    ] {
        assert!(GithubSpec::parse(s).is_err(), "{s}");
    }
    assert_eq!(
        select_token(Some("gh".into()), Some("github".into()), || panic!()),
        Some("gh".into())
    );
    assert_eq!(
        select_token(None, Some("github".into()), || panic!()),
        Some("github".into())
    );
    assert_eq!(
        select_token(None, None, || Some("fallback".into())),
        Some("fallback".into())
    );
    assert_eq!(
        select_token(Some("bad\r\nheader".into()), None, || panic!()),
        None
    );
}

#[cfg(unix)]
#[test]
fn github_managed_install_and_failed_update_preserve_provenance() {
    fn package(version: &str, body: &str) -> Vec<u8> {
        let manifest = format!(
            "[package]\nname = \"demo\"\nversion = \"{version}\"\n[library]\nprovider = \"demo\"\n[build]\nkind = \"lib\"\ntargets = [\"clif\"]\n"
        );
        archive(&[
            ("repo/faber.toml", manifest.as_bytes(), b'0'),
            ("repo/src/a.fab", body.as_bytes(), b'0'),
        ])
    }
    fn transport(sha: char, archive: Vec<u8>) -> impl FnMut(&str) -> Result<Vec<u8>, String> {
        move |url| {
            if url.contains("/commits/") {
                Ok(format!("{{\"sha\":\"{}\"}}", sha.to_string().repeat(40)).into_bytes())
            } else {
                Ok(archive.clone())
            }
        }
    }
    let home = tempfile::tempdir().unwrap();
    let spec = GithubSpec::parse("owner/repo@main").unwrap();
    let one = package("1.0.0", "@ public\nfn a() → signed { return 1 }\n");
    local_install::install_github_using(home.path(), &spec, transport('a', one)).unwrap();
    let active = home.path().join("libraries/demo/src/a.fab");
    assert!(
        local_install::list(home.path()).unwrap()[0]
            .source
            .to_str()
            .unwrap()
            .contains(&"a".repeat(40))
    );
    let old = std::fs::read(&active).unwrap();
    let other = GithubSpec::parse("other/repo@main").unwrap();
    let collision = package("9.0.0", "@ public\nfn a() → signed { return 9 }\n");
    assert!(
        local_install::install_github_using(home.path(), &other, transport('d', collision))
            .is_err()
    );
    assert_eq!(std::fs::read(&active).unwrap(), old);
    let bad = package("2.0.0", "not valid faber {{{");
    assert!(local_install::update_github_using(home.path(), "demo", transport('b', bad)).is_err());
    assert_eq!(std::fs::read(&active).unwrap(), old);
    assert!(
        local_install::list(home.path()).unwrap()[0]
            .source
            .to_str()
            .unwrap()
            .contains(&"a".repeat(40))
    );
    let two = package("2.0.0", "@ public\nfn a() → signed { return 2 }\n");
    local_install::update_github_using(home.path(), "demo", transport('c', two)).unwrap();
    assert!(
        std::fs::read_to_string(active)
            .unwrap()
            .contains("return 2")
    );
    assert!(
        local_install::list(home.path()).unwrap()[0]
            .source
            .to_str()
            .unwrap()
            .contains(&"c".repeat(40))
    );
    let current = std::fs::read(home.path().join("libraries/demo/src/a.fab")).unwrap();
    let invalid = package("3.0.0", "broken {{{");
    assert!(
        local_install::install_github_using_force(
            home.path(),
            &other,
            true,
            transport('d', invalid)
        )
        .is_err()
    );
    assert_eq!(
        std::fs::read(home.path().join("libraries/demo/src/a.fab")).unwrap(),
        current
    );
    let previous_link = std::fs::read_link(home.path().join("libraries/demo")).unwrap();
    let replacement = package("3.0.0", "@ public\nfn a() → signed { return 3 }\n");
    local_install::install_github_using_force(
        home.path(),
        &other,
        true,
        transport('d', replacement),
    )
    .unwrap();
    assert_ne!(
        std::fs::read_link(home.path().join("libraries/demo")).unwrap(),
        previous_link
    );
    assert!(
        local_install::list(home.path()).unwrap()[0]
            .source
            .to_str()
            .unwrap()
            .contains("other/repo@main")
    );
    assert!(
        std::fs::read_to_string(home.path().join("libraries/demo/src/a.fab"))
            .unwrap()
            .contains("return 3")
    );
    local_install::remove(home.path(), "demo").unwrap();
    std::fs::write(home.path().join("libraries/demo"), "unmanaged").unwrap();
    let candidate = package("4.0.0", "@ public\nfn a() → signed { return 4 }\n");
    assert!(
        local_install::install_github_using_force(
            home.path(),
            &other,
            true,
            transport('e', candidate)
        )
        .is_err()
    );
    assert_eq!(
        std::fs::read_to_string(home.path().join("libraries/demo")).unwrap(),
        "unmanaged"
    );
}

#[test]
fn shorthand_falls_back_when_workspace_manifest_is_missing() {
    use faber_cli::package::github_install::resolve_and_install;
    let mut seen = Vec::new();
    resolve_and_install("cuda", |spec| {
        seen.push(spec.repo.clone());
        if spec.member.is_some() {
            download_using(spec, |url| {
                if url.contains("/commits/") {
                    Ok(format!("{{\"sha\":\"{}\"}}", "a".repeat(40)).into_bytes())
                } else {
                    Ok(archive(&[("repo/README", b"no workspace", b'0')]))
                }
            })
            .map(|_| ())
        } else {
            Ok(())
        }
    })
    .unwrap();
    assert_eq!(seen, ["faber-emit", "faber-emit-cuda"]);
    let mut seen = Vec::new();
    resolve_and_install("gradus", |spec| {
        seen.push(spec.repo.clone());
        if spec.member.is_some() {
            download_using(spec, |url| {
                if url.contains("/commits/") {
                    Ok(format!("{{\"sha\":\"{}\"}}", "a".repeat(40)).into_bytes())
                } else {
                    Ok(archive(&[("repo/README", b"no workspace", b'0')]))
                }
            })
            .map(|_| ())
        } else if spec.repo == "faber-emit-gradus" {
            Err("GitHub request failed (HTTP 404)".into())
        } else {
            Ok(())
        }
    })
    .unwrap();
    assert_eq!(seen, ["faber-emit", "faber-emit-gradus", "gradus"]);
}

#[test]
fn official_shorthand_falls_back_only_for_missing_candidates() {
    use faber_cli::package::github_install::resolve_and_install;
    let mut seen = Vec::new();
    resolve_and_install("faber-emit-cuda@v1", |spec| {
        seen.push(spec.clone());
        if seen.len() == 1 {
            Err("workspace member is not declared".into())
        } else {
            Ok(())
        }
    })
    .unwrap();
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0].repo, "faber-emit");
    assert_eq!(seen[0].member.as_deref(), Some("cuda"));
    assert_eq!(seen[1].repo, "faber-emit-cuda");
    assert_eq!(seen[1].reference.as_deref(), Some("v1"));
    resolve_and_install("cuda@release/v1", |spec| {
        assert_eq!(spec.reference.as_deref(), Some("release/v1"));
        Ok(())
    })
    .unwrap();
    let mut count = 0;
    assert!(
        resolve_and_install("cuda", |_| {
            count += 1;
            Err("HTTP 403".into())
        })
        .is_err()
    );
    assert_eq!(count, 1);
    let mut seen = Vec::new();
    resolve_and_install("gradus", |spec| {
        seen.push(spec.repo.clone());
        if seen.len() < 3 {
            Err("GitHub request failed (HTTP 404); access denied".into())
        } else {
            Ok(())
        }
    })
    .unwrap();
    assert_eq!(seen, ["faber-emit", "faber-emit-gradus", "gradus"]);
}

#[test]
fn github_request_sends_auth_and_redacts_error_bodies() {
    use faber_cli::package::github_install::{HttpResponse, request_using};
    let error = request_using(
        "https://api.github.com/repos/owner/repo",
        Some("top-secret"),
        |url, headers| {
            assert_eq!(url, "https://api.github.com/repos/owner/repo");
            assert!(
                headers
                    .iter()
                    .any(|(name, value)| name == "Authorization" && value == "Bearer top-secret")
            );
            Ok(HttpResponse {
                status: 404,
                headers: vec![],
                body: b"top-secret".to_vec(),
            })
        },
    )
    .unwrap_err();
    assert!(error.contains("HTTP 404"));
    assert!(error.contains("GH_TOKEN"));
    assert!(!error.contains("top-secret"));
    let error = request_using(
        "https://api.github.com/repos/o/r",
        Some("top-secret"),
        |_, _| Err(()),
    )
    .unwrap_err();
    assert!(!error.contains("top-secret"));
    assert!(
        request_using(
            "http://api.github.com/repos/o/r",
            Some("top-secret"),
            |_, _| panic!()
        )
        .is_err()
    );
    assert!(
        request_using(
            "https://api.github.com/repos/o/r",
            Some("bad\r\nInjected: x"),
            |_, _| panic!()
        )
        .is_err()
    );
}

#[test]
fn github_commit_must_be_a_full_sha_before_archive_fetch() {
    let spec = GithubSpec::parse("owner/repo@release/v1").unwrap();
    let mut calls = 0;
    let error = download_using(&spec, |url| {
        calls += 1;
        assert!(url.ends_with("/commits/release%2Fv1"));
        Ok(b"{\"sha\":\"not-a-commit\"}".to_vec())
    })
    .unwrap_err();
    assert!(error.contains("commit SHA"));
    assert_eq!(calls, 1);
}
