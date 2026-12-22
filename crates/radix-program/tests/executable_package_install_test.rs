//! Executable package installation: leaf screening, staged builds, hybrid lifecycle,
//! prebuilt checksums, and source collisions, without live services or a product build.
use faber_cli::package::github_install::{GithubSpec, release_asset_using, verify_checksum};
use faber_cli::package::leaf_screen::{declared_leaves, parse_allow, screen};
use faber_cli::package::local_install::{self, Build, Listed, Options};
use std::cell::Cell;
use std::path::{Path, PathBuf};

const CAPS: &str =
    r#"{"protocol_version":1,"target":"odin","input_tiers":[{"tier":"mir","schema_version":2}]}"#;

fn plugin(name: &str, roles: &str) -> PathBuf {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join(name);
    std::fs::create_dir_all(source.join("src")).unwrap();
    std::fs::write(
        source.join("faber.toml"),
        format!(
            "[package]\nname = \"{name}\"\nversion = \"1.0.0\"\n{roles}\n[paths]\nentry = \"src/odin.fab\"\n[build]\nkind = \"bin\"\n"
        ),
    )
    .unwrap();
    std::fs::write(
        source.join("src/hello.fab"),
        "@ public\nfn hello() → signed {\n  return 1\n}\n",
    )
    .unwrap();
    std::fs::write(source.join("src/odin.fab"), "# plugin entry\n").unwrap();
    std::fs::write(source.join("src/wy.fab"), "# lifter entry\n").unwrap();
    dir.into_path().join(name)
}

fn script(caps: &str) -> Vec<u8> {
    format!("#!/bin/sh\nif [ \"$1\" = capabilities ]; then printf '%s' '{caps}'; fi\nexit 0\n")
        .into_bytes()
}

fn hybrid() -> PathBuf {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("wenyan");
    let _ = dir.keep();
    std::fs::create_dir_all(source.join("src")).unwrap();
    std::fs::write(
        source.join("faber.toml"),
        "[package]\nname = \"wenyan\"\nversion = \"1.0.0\"\n[library]\nprovider = \"wenyan\"\n[emitter]\ntarget = \"odin\"\nentry = \"src/odin.fab\"\n[lifter]\nlanguage = \"wenyan\"\nentry = \"src/wy.fab\"\n[build]\nkind = \"lib\"\ntargets = [\"clif\"]\n",
    )
    .unwrap();
    std::fs::write(
        source.join("src/hello.fab"),
        "@ public\nfn hello() → signed {\n  return 1\n}\n",
    )
    .unwrap();
    std::fs::write(
        source.join("src/odin.fab"),
        "# uses norma:stdio for progress\n",
    )
    .unwrap();
    std::fs::write(
        source.join("src/wy.fab"),
        "# uses norma:fs to read sources\n",
    )
    .unwrap();
    source
}

fn counter() -> &'static Cell<usize> {
    Box::leak(Box::new(Cell::new(0)))
}

fn injected(caps: &'static str, calls: &'static Cell<usize>) -> Options {
    Options {
        force: false,
        allow_leaves: Vec::new(),
        build: Build::Injected(Box::new(move |_, _| {
            calls.set(calls.get() + 1);
            Ok(script(caps))
        })),
        verify: None,
    }
}

fn listed(home: &Path) -> Vec<Listed> {
    local_install::list(home).unwrap()
}

#[test]
fn leaf_screen_collects_references_and_refuses_unapproved_leaves() {
    assert_eq!(
        declared_leaves("import from \"norma:console\"\n// norma:http.get(1)\n")
            .into_iter()
            .collect::<Vec<_>>(),
        ["console", "http"]
    );
    assert_eq!(
        declared_leaves("norma: nonorma:x1")
            .into_iter()
            .collect::<Vec<_>>(),
        ["x1"]
    );
    assert_eq!(parse_allow("").unwrap(), Vec::<String>::new());
    assert_eq!(parse_allow("  ").unwrap(), Vec::<String>::new());
    assert!(parse_allow("http,,fs").is_err());
    assert_eq!(parse_allow("http, fs").unwrap(), ["http", "fs"]);
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(dir.path().join("src")).unwrap();
    std::fs::write(dir.path().join("src/a.fab"), "# norma:process").unwrap();
    std::fs::write(dir.path().join("src/b.txt"), "norma:tcp").unwrap();
    std::fs::write(dir.path().join("src/c.fab"), "# norma:fs norma:websocket").unwrap();
    assert_eq!(
        screen(dir.path(), &[]).unwrap_err(),
        "package uses Norma leaves process, websocket that are not approved; rerun with --allow-leaves process,websocket"
    );
    assert_eq!(
        screen(dir.path(), &["websocket".into(), "process".into()]).unwrap(),
        ["fs", "process", "websocket"]
    );
    assert!(screen(dir.path(), &["bad leaf".into()]).is_err());
}

#[cfg(unix)]
#[test]
fn hybrid_package_installs_every_role_and_removes_as_a_whole() {
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path().join("home");
    let source = hybrid();
    local_install::install_with(&home, &source, injected(CAPS, counter())).unwrap();
    let [package] = <[Listed; 1]>::try_from(listed(&home)).unwrap();
    assert_eq!(package.roles, ["library", "emitter", "lifter"]);
    assert_eq!(package.leaves, ["fs", "stdio"]);
    assert!(home.join("libraries/wenyan/src/hello.fab").is_file());
    assert_eq!(
        faber_cli::lift::discover_in("wenyan", &[home.join("lifters")])
            .unwrap()
            .file_name(),
        Some("faber-lift-wenyan".as_ref())
    );
    let emitter = home.join("emitters/faber-emit-odin");
    assert!(emitter.is_file());
    let output = std::process::Command::new(&emitter)
        .arg("capabilities")
        .output()
        .unwrap();
    assert_eq!(String::from_utf8(output.stdout).unwrap(), CAPS);
    local_install::remove(&home, "wenyan").unwrap();
    assert!(!home.join("libraries/wenyan").exists());
    assert!(!home.join("emitters/faber-emit-odin").exists());
    assert!(!home.join("lifters/faber-lift-wenyan").exists());
    assert!(listed(&home).is_empty());
    assert_eq!(
        std::fs::read_dir(home.join("library-packages"))
            .unwrap()
            .count(),
        0
    );
}

#[cfg(unix)]
#[test]
fn unapproved_leaf_is_refused_before_any_build_and_approved_afterwards() {
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path().join("home");
    let source = hybrid();
    std::fs::write(source.join("src/odin.fab"), "# norma:http").unwrap();
    let calls = counter();
    let error = local_install::install_with(&home, &source, injected(CAPS, calls)).unwrap_err();
    assert!(error.contains("Norma leaves http"), "{error}");
    assert_eq!(calls.get(), 0, "screening must precede the build");
    assert!(listed(&home).is_empty());
    let mut options = injected(CAPS, calls);
    options.allow_leaves = parse_allow("http").unwrap();
    local_install::install_with(&home, &source, options).unwrap();
    assert_eq!(calls.get(), 2, "each executable entry is built");
    assert_eq!(listed(&home)[0].leaves, ["fs", "http"]);
}

#[cfg(unix)]
#[test]
fn core_targets_and_norma_are_never_shadowed() {
    let temp = tempfile::tempdir().unwrap();
    for (roles, error) in [
        (
            "[emitter]\ntarget = \"clif\"\nentry = \"src/odin.fab\"\n",
            "cannot shadow built-in target `clif`",
        ),
        (
            "[emitter]\ntarget = \"../x\"\nentry = \"src/odin.fab\"\n",
            "invalid emitter target `../x`",
        ),
        (
            "[emitter]\ntarget = \"norma\"\nentry = \"src/odin.fab\"\n",
            "invalid emitter target `norma`",
        ),
        (
            "[lifter]\nlanguage = \"norma\"\nentry = \"src/wy.fab\"\n",
            "cannot shadow embedded norma with lifter `norma`",
        ),
        (
            "[emitter]\ntarget = \"odin\"\nentry = \"../escape.fab\"\n",
            "invalid plugin entry `../escape.fab`",
        ),
        (
            "[emitter]\ntarget = \"odin\"\nentry = \"src/missing.fab\"\n",
            "plugin entry `src/missing.fab` is missing",
        ),
    ] {
        let source = plugin("bad", roles);
        let home = temp.path().join("home");
        let actual =
            local_install::install_with(&home, &source, injected(CAPS, counter())).unwrap_err();
        assert!(actual.contains(error), "{roles}: {actual}");
        assert!(listed(&home).is_empty());
    }
}

#[cfg(unix)]
#[test]
fn failed_handshake_keeps_the_prior_installation_active() {
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path().join("home");
    let source = hybrid();
    local_install::install_with(&home, &source, injected(CAPS, counter())).unwrap();
    let before = std::fs::read_link(home.join("emitters/faber-emit-odin")).unwrap();
    let error = local_install::update_with(
        &home,
        "wenyan",
        Options {
            force: true,
            allow_leaves: Vec::new(),
            build: Build::Injected(Box::new(|_, _| {
                Ok(b"#!/bin/sh\necho '{\"protocol_version\":2}'\nexit 0\n".to_vec())
            })),
            verify: None,
        },
    )
    .unwrap_err();
    assert!(error.contains("handshake failed"), "{error}");
    assert_eq!(
        std::fs::read_link(home.join("emitters/faber-emit-odin")).unwrap(),
        before
    );
    assert_eq!(listed(&home)[0].roles, ["library", "emitter", "lifter"]);
    // A build that fails outright is just as inert.
    let error = local_install::update_with(
        &home,
        "wenyan",
        Options {
            force: true,
            allow_leaves: Vec::new(),
            build: Build::Injected(Box::new(|_, _| Err("toolchain missing".into()))),
            verify: None,
        },
    )
    .unwrap_err();
    assert_eq!(error, "toolchain missing");
    assert_eq!(
        std::fs::read_link(home.join("emitters/faber-emit-odin")).unwrap(),
        before
    );
}

#[cfg(unix)]
#[test]
fn another_source_needs_force_and_force_replaces_the_whole_package() {
    let spec = GithubSpec::parse("owner/repo").unwrap();
    let other = GithubSpec::parse("someone/else").unwrap();
    let dir = tempfile::tempdir().unwrap();
    let source = hybrid();
    let tar = tarball(&source);
    let fetch = |tar: Vec<u8>| {
        move |url: &str| -> Result<Vec<u8>, String> {
            if url.contains("/commits/") {
                Ok(format!("{{\"sha\":\"{}\"}}", "b".repeat(40)).into_bytes())
            } else {
                Ok(tar.clone())
            }
        }
    };
    let home = dir.path().join("home");
    local_install::install_github_using_with(
        &home,
        &spec,
        injected(CAPS, counter()),
        fetch(tar.clone()),
    )
    .unwrap();
    assert!(
        listed(&home)[0]
            .source
            .to_str()
            .unwrap()
            .starts_with("github:owner/repo")
    );
    // Without --force a package from another repository is refused, and nothing changes.
    let error = local_install::install_github_using_with(
        &home,
        &other,
        injected(CAPS, counter()),
        fetch(tar.clone()),
    )
    .unwrap_err();
    assert_eq!(error, "package name is already installed: wenyan");
    assert!(
        listed(&home)[0]
            .source
            .to_str()
            .unwrap()
            .starts_with("github:owner/repo")
    );
    assert_eq!(
        std::fs::read_dir(home.join("library-packages"))
            .unwrap()
            .count(),
        1
    );
    // With --force the same identity from another source replaces every role at once.
    let mut forced = injected(CAPS, counter());
    forced.force = true;
    local_install::install_github_using_with(&home, &other, forced, fetch(tar)).unwrap();
    assert!(
        listed(&home)[0]
            .source
            .to_str()
            .unwrap()
            .starts_with("github:someone/else")
    );
    assert_eq!(listed(&home).len(), 1);
    assert_eq!(
        std::fs::read_dir(home.join("library-packages"))
            .unwrap()
            .count(),
        1
    );
    assert!(home.join("emitters/faber-emit-odin").is_file());
    assert!(home.join("lifters/faber-lift-wenyan").is_file());
    // An unmanaged file at an executable destination is never replaced or removed.
    std::fs::remove_file(home.join("emitters/faber-emit-odin")).unwrap();
    std::fs::write(home.join("emitters/faber-emit-odin"), "unmanaged").unwrap();
    assert!(local_install::remove(&home, "wenyan").is_err());
    assert_eq!(
        std::fs::read_to_string(home.join("emitters/faber-emit-odin")).unwrap(),
        "unmanaged"
    );
}

fn tarball(source: &Path) -> Vec<u8> {
    let mut tar = Vec::new();
    let mut files = Vec::new();
    collect(source, Path::new(""), &mut files);
    for (relative, content) in files {
        let name = format!("repo-sha/{relative}");
        let mut h = [0u8; 512];
        h[..name.len()].copy_from_slice(name.as_bytes());
        h[100..108].copy_from_slice(b"0000644\0");
        h[108..116].copy_from_slice(b"0000000\0");
        h[116..124].copy_from_slice(b"0000000\0");
        h[124..136].copy_from_slice(format!("{:011o}\0", content.len()).as_bytes());
        h[136..148].copy_from_slice(b"00000000000\0");
        h[148..156].fill(b' ');
        h[156] = b'0';
        h[257..263].copy_from_slice(b"ustar\0");
        h[263..265].copy_from_slice(b"00");
        let sum: u32 = h.iter().map(|b| *b as u32).sum();
        h[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
        tar.extend_from_slice(&h);
        tar.extend_from_slice(&content);
        tar.resize(tar.len().div_ceil(512) * 512, 0);
    }
    let root = b"repo-sha/";
    let mut h = [0u8; 512];
    h[..root.len()].copy_from_slice(root);
    h[100..108].copy_from_slice(b"0000755\0");
    h[108..116].copy_from_slice(b"0000000\0");
    h[116..124].copy_from_slice(b"0000000\0");
    h[124..136].copy_from_slice(b"00000000000\0");
    h[136..148].copy_from_slice(b"00000000000\0");
    h[148..156].fill(b' ');
    h[156] = b'5';
    h[257..263].copy_from_slice(b"ustar\0");
    h[263..265].copy_from_slice(b"00");
    let sum: u32 = h.iter().map(|b| *b as u32).sum();
    h[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
    tar.extend_from_slice(&h);
    tar.resize(tar.len() + 1024, 0);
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
            crc = (crc >> 1) ^ (0xedb88320 & u32::wrapping_sub(0, crc & 1));
        }
    }
    gz.extend_from_slice(&(!crc).to_le_bytes());
    gz.extend_from_slice(&(tar.len() as u32).to_le_bytes());
    gz
}

fn collect(root: &Path, relative: &Path, files: &mut Vec<(String, Vec<u8>)>) {
    let mut entries: Vec<_> = std::fs::read_dir(root.join(relative))
        .unwrap()
        .flatten()
        .collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let path = relative.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            collect(root, &path, files);
        } else {
            files.push((
                path.to_str().unwrap().to_owned(),
                std::fs::read(root.join(&path)).unwrap(),
            ));
        }
    }
}

#[test]
fn prebuilt_release_asset_is_verified_against_its_companion() {
    let spec = GithubSpec::parse("owner/faber-emit-odin").unwrap();
    let binary = b"#!/bin/sh\necho odin\n".to_vec();
    let digest = faber_cli::package::github_install::sha256_hex(&binary);
    let metadata = format!(
        "{{\"assets\":[{{\"name\":\"faber-emit-odin\",\"id\":11}},{{\"name\":\"faber-emit-odin.sha256\",\"id\":12}}]}}"
    );
    let urls: &'static Cell<Vec<String>> = Box::leak(Box::new(Cell::new(Vec::new())));
    // `transport` labels each URL with the transport that served it: release metadata comes
    // from the JSON API request, asset bodies from the octet-stream asset request.
    fn ok(
        transport: &'static str,
        companion: &str,
        metadata: &str,
        urls: &'static Cell<Vec<String>>,
        binary: Vec<u8>,
    ) -> impl FnMut(&str) -> Result<Vec<u8>, String> {
        let (companion, metadata) = (companion.to_owned(), metadata.to_owned());
        move |url: &str| -> Result<Vec<u8>, String> {
            let mut seen = urls.take();
            seen.push(format!("{transport}:{url}"));
            urls.set(seen);
            match url.rsplit('/').next() {
                Some("v1") if transport == "json" => Ok(metadata.as_bytes().to_vec()),
                Some("11") if transport == "asset" => Ok(binary.clone()),
                Some("12") if transport == "asset" => Ok(companion.as_bytes().to_vec()),
                _ => panic!("unexpected {transport} {url}"),
            }
        }
    }
    let asset = release_asset_using(
        &spec,
        "v1",
        "faber-emit-odin",
        ok("json", "", &metadata, urls, binary.clone()),
        ok(
            "asset",
            &format!("{digest}  faber-emit-odin\n"),
            &metadata,
            urls,
            binary.clone(),
        ),
    )
    .unwrap();
    assert_eq!(asset, binary);
    let calls = urls.take();
    assert_eq!(
        calls,
        [
            "json:https://api.github.com/repos/owner/faber-emit-odin/releases/tags/v1",
            "asset:https://api.github.com/repos/owner/faber-emit-odin/releases/assets/11",
            "asset:https://api.github.com/repos/owner/faber-emit-odin/releases/assets/12",
        ]
    );
    let bad = release_asset_using(
        &spec,
        "v1",
        "faber-emit-odin",
        ok("json", "", &metadata, urls, binary.clone()),
        ok("asset", "not-a-digest", &metadata, urls, binary.clone()),
    )
    .unwrap_err();
    assert!(bad.contains("malformed"), "{bad}");
    let wrong = faber_cli::package::github_install::sha256_hex(b"other");
    let bad = release_asset_using(
        &spec,
        "v1",
        "faber-emit-odin",
        ok("json", "", &metadata, urls, binary.clone()),
        ok("asset", &wrong, &metadata, urls, binary.clone()),
    )
    .unwrap_err();
    assert!(
        bad.starts_with("checksum mismatch: release asset is"),
        "{bad}"
    );
    let missing = release_asset_using(
        &spec,
        "v1",
        "faber-emit-odin",
        ok("json", &digest, r#"{"assets":[]}"#, urls, binary.clone()),
        ok("asset", &digest, r#"{"assets":[]}"#, urls, binary.clone()),
    )
    .unwrap_err();
    assert_eq!(missing, "release has no asset `faber-emit-odin`");
    let no_companion = release_asset_using(
        &spec,
        "v1",
        "faber-emit-odin",
        ok(
            "json",
            &digest,
            r#"{"assets":[{"name":"faber-emit-odin","id":11}]}"#,
            urls,
            binary.clone(),
        ),
        ok("asset", &digest, &metadata, urls, binary.clone()),
    )
    .unwrap_err();
    assert_eq!(
        no_companion,
        "release has no asset `faber-emit-odin.sha256`"
    );
    assert!(
        release_asset_using(
            &spec,
            "v1",
            "../x",
            ok("json", "", &metadata, urls, binary.clone()),
            ok("asset", &digest, &metadata, urls, binary.clone())
        )
        .is_err()
    );
    assert!(
        release_asset_using(
            &spec,
            "a/b",
            "faber-emit-odin",
            ok("json", "", &metadata, urls, binary.clone()),
            ok("asset", &digest, &metadata, urls, binary.clone())
        )
        .is_err()
    );
    assert!(verify_checksum(&binary, format!("{digest}\n").as_bytes()).is_ok());
    assert!(verify_checksum(&binary, format!("{digest}").as_bytes()).is_ok());
    assert!(verify_checksum(&binary, b"").is_err());
}

#[test]
fn authenticated_asset_request_sends_a_bearer_header_and_sanitizes_failures() {
    use faber_cli::package::github_install::{HttpResponse, request_asset_using, request_using};
    let mut seen = Vec::new();
    let body = request_asset_using(
        "https://api.github.com/repos/o/r/releases/assets/1",
        Some("ghp_secret"),
        |url, headers| {
            seen.push((url.to_owned(), headers.to_vec()));
            Ok(HttpResponse {
                status: 200,
                headers: Vec::new(),
                body: b"binary".to_vec(),
            })
        },
    )
    .unwrap();
    assert_eq!(body, b"binary");
    let (_, headers) = &seen[0];
    assert_eq!(
        headers[1],
        ("Accept".into(), "application/octet-stream".into())
    );
    assert_eq!(
        headers[2],
        ("Authorization".into(), "Bearer ghp_secret".into())
    );
    let denied = request_using(
        "https://api.github.com/repos/o/r/commits/HEAD",
        Some("ghp_secret"),
        |_, _| Err(()),
    )
    .unwrap_err();
    assert!(!denied.contains("ghp_secret"));
    assert_eq!(denied, "GitHub request failed");
    let forbidden = request_asset_using(
        "https://api.github.com/repos/o/r/releases/assets/1",
        Some("ghp_secret"),
        |_, _| {
            Ok(HttpResponse {
                status: 404,
                headers: Vec::new(),
                body: b"ghp_secret leaked".to_vec(),
            })
        },
    )
    .unwrap_err();
    assert!(!forbidden.contains("ghp_secret"));
    assert!(forbidden.contains("HTTP 404") && forbidden.contains("gh auth login"));
    assert!(request_asset_using("https://evil.example/x", None, |_, _| Err(())).is_err());
    assert!(
        request_asset_using("https://api.github.com/x", Some("bad token\n"), |_, _| Err(
            ()
        ))
        .is_err()
    );
}

#[cfg(unix)]
#[test]
fn installed_lifter_is_discovered_and_its_output_passes_checked_preparation() {
    use std::process::Stdio;
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path().join("home");
    let source = hybrid();
    // One injected script serves both entries: it answers `capabilities` and lifts on stdin.
    local_install::install_with(
        &home,
        &source,
        Options {
            force: false,
            allow_leaves: Vec::new(),
            build: Build::Injected(Box::new(|_, _| {
                Ok(b"#!/bin/sh\nif [ \"$1\" = capabilities ]; then printf '%s' '{\"protocol_version\":1,\"target\":\"odin\",\"input_tiers\":[{\"tier\":\"mir\",\"schema_version\":2}]}'; exit 0; fi\nprintf '+++ faber\\n'; cat\n".to_vec())
            })),
            verify: None,
        },
    )
    .unwrap();
    let lifter = faber_cli::lift::discover_in("wenyan", &[home.join("lifters")]).unwrap();
    let input = temp.path().join("foreign.wy");
    std::fs::write(&input, "@ public\nfn hello() → signed {\n  return 1\n}\n").unwrap();
    let lifted =
        faber_cli::lift::lift_source(&lifter, Stdio::from(std::fs::File::open(&input).unwrap()))
            .unwrap();
    // Checked preparation: the lifted document parses with the compiler's section parser and
    // analyzes as a package, exactly as `faber emit` would prepare it for an emitter.
    let sections =
        radix_module::driver::split_frontmatter(std::str::from_utf8(&lifted).unwrap()).unwrap();
    assert!(sections.has_program && sections.ir_sections().is_empty());
    let package = temp.path().join("lifted");
    std::fs::create_dir_all(package.join("src")).unwrap();
    std::fs::write(
        package.join("faber.toml"),
        "[package]\nname = \"lifted\"\nversion = \"0.1.0\"\n[build]\nkind = \"bin\"\n[paths]\nentry = \"main.fab\"\n",
    )
    .unwrap();
    std::fs::write(package.join("src/main.fab"), &lifted).unwrap();
    radix_program::analyze::analyze_package(
        &faber_cli::package::product_locale_base(),
        &package,
        &faber_cli::package::faber_analysis_seams(),
    )
    .unwrap();
    // The lifter boundary validates the envelope only; the compiler checks the program.
    std::fs::write(&input, "@ public\nfn broken( → signed {\n").unwrap();
    let lifted =
        faber_cli::lift::lift_source(&lifter, Stdio::from(std::fs::File::open(&input).unwrap()))
            .unwrap();
    std::fs::write(package.join("src/main.fab"), &lifted).unwrap();
    assert!(
        radix_program::analyze::analyze_package(
            &faber_cli::package::product_locale_base(),
            &package,
            &faber_cli::package::faber_analysis_seams(),
        )
        .is_err()
    );
}

#[cfg(unix)]
#[test]
fn leaf_screening_applies_to_executable_roles_only() {
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path().join("home");
    let source = hybrid();
    // Drop both executable roles: the library keeps an unapproved Norma mention in a comment.
    std::fs::write(
        source.join("faber.toml"),
        "[package]\nname = \"wenyan\"\nversion = \"1.0.0\"\n[library]\nprovider = \"wenyan\"\n[build]\nkind = \"lib\"\ntargets = [\"clif\"]\n",
    )
    .unwrap();
    std::fs::write(source.join("src/odin.fab"), "# norma:process").unwrap();
    local_install::install_with(&home, &source, injected(CAPS, counter())).unwrap();
    assert_eq!(listed(&home)[0].roles, ["library"]);
    assert_eq!(listed(&home)[0].leaves, Vec::<String>::new());
    local_install::update_with(&home, "wenyan", injected(CAPS, counter())).unwrap();
    assert_eq!(listed(&home)[0].roles, ["library"]);
    // The same mention in an executable package is refused without approval.
    let home = temp.path().join("executable");
    let source = hybrid();
    std::fs::write(source.join("src/odin.fab"), "# norma:process").unwrap();
    let error = local_install::install_with(&home, &source, injected(CAPS, counter())).unwrap_err();
    assert!(error.contains("Norma leaves process"), "{error}");
}

#[cfg(unix)]
#[test]
fn executable_only_package_is_listed_updated_and_removed() {
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path().join("home");
    let source = plugin(
        "faber-emit-odin",
        "[emitter]\ntarget = \"odin\"\nentry = \"src/odin.fab\"\n",
    );
    local_install::install_with(&home, &source, injected(CAPS, counter())).unwrap();
    let [package] = <[Listed; 1]>::try_from(listed(&home)).unwrap();
    assert_eq!(package.key, "faber-emit-odin");
    assert_eq!(package.roles, ["emitter"]);
    assert_eq!(package.emitter.as_deref(), Some("odin"));
    assert_eq!(package.lifter, None);
    let active = home.join("emitters/faber-emit-odin");
    assert_eq!(package.path, active);
    // A link bearing the package name instead of its declared target is not managed.
    let alias = home.join("emitters/faber-emit-faber-emit-odin");
    std::fs::rename(&active, &alias).unwrap();
    assert!(listed(&home).is_empty());
    assert!(local_install::remove(&home, &package.key).is_err());
    std::fs::rename(&alias, &active).unwrap();
    let prior = std::fs::read_link(&active).unwrap();
    local_install::update_with(&home, &package.key, injected(CAPS, counter())).unwrap();
    assert_ne!(std::fs::read_link(&active).unwrap(), prior);
    assert_eq!(listed(&home)[0].roles, ["emitter"]);
    local_install::remove(&home, &package.key).unwrap();
    assert!(!active.exists());
    assert!(listed(&home).is_empty());
    assert_eq!(
        std::fs::read_dir(home.join("library-packages"))
            .unwrap()
            .count(),
        0
    );
}

#[cfg(unix)]
#[test]
fn lifter_only_package_is_managed_by_package_name() {
    let home = tempfile::tempdir().unwrap();
    let source = plugin(
        "faber-lift-wenyan",
        "[lifter]\nlanguage = \"wenyan\"\nentry = \"src/wy.fab\"\n",
    );
    local_install::install_with(home.path(), &source, injected(CAPS, counter())).unwrap();
    let [package] = <[Listed; 1]>::try_from(listed(home.path())).unwrap();
    assert_eq!(package.key, "faber-lift-wenyan");
    assert_eq!(package.lifter.as_deref(), Some("wenyan"));
    assert_eq!(package.path, home.path().join("lifters/faber-lift-wenyan"));
    local_install::update_with(home.path(), &package.key, injected(CAPS, counter())).unwrap();
    local_install::remove(home.path(), &package.key).unwrap();
    assert!(std::fs::symlink_metadata(package.path).is_err());
    assert!(listed(home.path()).is_empty());
}

#[cfg(unix)]
#[test]
fn failed_update_rolls_back_every_link_change() {
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path().join("home");
    let source = hybrid();
    local_install::install_with(&home, &source, injected(CAPS, counter())).unwrap();
    let before: Vec<_> = [
        "libraries/wenyan",
        "emitters/faber-emit-odin",
        "lifters/faber-lift-wenyan",
    ]
    .iter()
    .map(|path| {
        (
            home.join(path),
            std::fs::read_link(home.join(path)).unwrap(),
        )
    })
    .collect();
    // The lifter link is replaced by an unmanaged file: the library and emitter links were
    // already swapped when the refusal comes, and must point at the prior snapshot again.
    std::fs::remove_file(home.join("lifters/faber-lift-wenyan")).unwrap();
    std::fs::write(home.join("lifters/faber-lift-wenyan"), "unmanaged").unwrap();
    let error = local_install::update_with(&home, "wenyan", injected(CAPS, counter())).unwrap_err();
    assert_eq!(error, "active package changed during update");
    for (path, target) in &before[..2] {
        assert_eq!(
            std::fs::read_link(path).unwrap(),
            *target,
            "{}",
            path.display()
        );
    }
    assert_eq!(
        std::fs::read_to_string(home.join("lifters/faber-lift-wenyan")).unwrap(),
        "unmanaged"
    );
    assert_eq!(listed(&home)[0].roles, ["library", "emitter", "lifter"]);
    assert_eq!(
        std::fs::read_dir(home.join("library-packages"))
            .unwrap()
            .count(),
        1,
        "the staged snapshot is discarded"
    );
    // A package that gains a role whose destination is taken is refused as well: its
    // emitter link is restored and the unmanaged lifter file stays.
    let home = temp.path().join("gained-role");
    let source = plugin(
        "odin",
        "[emitter]\ntarget = \"odin\"\nentry = \"src/odin.fab\"\n",
    );
    local_install::install_with(&home, &source, injected(CAPS, counter())).unwrap();
    let emitter = home.join("emitters/faber-emit-odin");
    let before = std::fs::read_link(&emitter).unwrap();
    std::fs::create_dir_all(home.join("lifters")).unwrap();
    std::fs::write(home.join("lifters/faber-lift-wenyan"), "unmanaged").unwrap();
    std::fs::write(
        source.join("faber.toml"),
        "[package]\nname = \"odin\"\nversion = \"1.0.0\"\n[emitter]\ntarget = \"odin\"\nentry = \"src/odin.fab\"\n[lifter]\nlanguage = \"wenyan\"\nentry = \"src/wy.fab\"\n[paths]\nentry = \"src/odin.fab\"\n[build]\nkind = \"bin\"\n",
    )
    .unwrap();
    let error = local_install::update_with(&home, "odin", injected(CAPS, counter())).unwrap_err();
    assert!(error.starts_with("File exists"), "{error}");
    assert_eq!(std::fs::read_link(&emitter).unwrap(), before);
    assert_eq!(
        std::fs::read_to_string(home.join("lifters/faber-lift-wenyan")).unwrap(),
        "unmanaged"
    );
    assert_eq!(listed(&home)[0].roles, ["emitter"]);
}

#[cfg(unix)]
#[test]
fn each_declared_entry_is_built_and_verified_separately() {
    use std::process::Stdio;
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path().join("home");
    let source = hybrid();
    let entries: &'static std::cell::RefCell<Vec<String>> =
        Box::leak(Box::new(std::cell::RefCell::new(Vec::new())));
    let verified: &'static Cell<usize> = counter();
    local_install::install_with(
        &home,
        &source,
        Options {
            force: false,
            allow_leaves: Vec::new(),
            build: Build::Injected(Box::new(move |snapshot, entry| {
                assert!(snapshot.join(entry).is_file(), "{entry}");
                entries.borrow_mut().push(entry.to_owned());
                // The emitter entry answers the handshake; the lifter entry lifts stdin.
                Ok(if entry.ends_with("odin.fab") {
                    script(CAPS)
                } else {
                    b"#!/bin/sh\nprintf '+++ faber\\n'; cat\n".to_vec()
                })
            })),
            verify: Some(Box::new(move |_, target| {
                verified.set(verified.get() + 1);
                assert_eq!(target, "odin");
                Ok(())
            })),
        },
    )
    .unwrap();
    assert_eq!(*entries.borrow(), ["src/odin.fab", "src/wy.fab"]);
    assert_eq!(verified.get(), 1, "only the emitter declares capabilities");
    let lifter = faber_cli::lift::discover_in("wenyan", &[home.join("lifters")]).unwrap();
    let input = temp.path().join("foreign.wy");
    std::fs::write(&input, "@ public\nfn hello() → signed {\n  return 1\n}\n").unwrap();
    let lifted =
        faber_cli::lift::lift_source(&lifter, Stdio::from(std::fs::File::open(&input).unwrap()))
            .unwrap();
    let lifted = String::from_utf8(lifted).unwrap();
    assert!(
        lifted.starts_with("+++ faber\n") && lifted.contains("fn hello"),
        "{lifted}"
    );
    let output = std::process::Command::new(home.join("emitters/faber-emit-odin"))
        .arg("capabilities")
        .output()
        .unwrap();
    assert_eq!(String::from_utf8(output.stdout).unwrap(), CAPS);
}

#[cfg(unix)]
#[test]
fn prebuilt_installation_updates_from_its_release_with_the_full_verifier() {
    let spec = GithubSpec::parse("owner/language-pack").unwrap();
    let source = plugin(
        "language-pack",
        "[emitter]\ntarget = \"odin\"\nentry = \"src/odin.fab\"\n[lifter]\nlanguage = \"wenyan\"\nentry = \"src/wy.fab\"\n",
    );
    let tar = tarball(&source);
    let json = |url: &str| -> Result<Vec<u8>, String> {
        if url.contains("/commits/") {
            Ok(format!(r#"{{"sha":"{}"}}"#, "b".repeat(40)).into_bytes())
        } else if url.ends_with("/releases/tags/v1") {
            Ok(br#"{"assets":[
                {"name":"faber-emit-odin","id":11},
                {"name":"faber-emit-odin.sha256","id":12},
                {"name":"faber-lift-wenyan","id":21},
                {"name":"faber-lift-wenyan.sha256","id":22}
            ]}"#
            .to_vec())
        } else if url.contains("/tarball/") {
            Ok(tar.clone())
        } else {
            panic!("unexpected GitHub API request: {url}");
        }
    };
    let asset = |emitter: Vec<u8>, lifter: Vec<u8>, bad_lifter_checksum: bool| {
        move |url: &str| -> Result<Vec<u8>, String> {
            use faber_cli::package::github_install::sha256_hex;
            let id = url
                .strip_prefix("https://api.github.com/repos/owner/language-pack/releases/assets/")
                .unwrap();
            Ok(match id {
                "11" => emitter.clone(),
                "12" => format!("{}  faber-emit-odin\n", sha256_hex(&emitter)).into_bytes(),
                "21" => lifter.clone(),
                "22" => format!(
                    "{}  faber-lift-wenyan\n",
                    if bad_lifter_checksum {
                        "0".repeat(64)
                    } else {
                        sha256_hex(&lifter)
                    },
                )
                .into_bytes(),
                _ => panic!("unexpected release asset: {url}"),
            })
        }
    };
    let first_emitter = format!(
        "#!/bin/sh\ncase \"$1\" in\ncapabilities) printf '%s' '{caps}';;\nemit) grep -Fxq '+++ sexp hir' && printf 'emitted';;\n*) exit 1;;\nesac\n",
        caps = serde_json::json!({
            "protocol_version": 1,
            "target": "odin",
            "input_tiers": [{"tier": "hir", "schema_version": radix_hir_fhir::SCHEMA_VERSION}]
        }),
    )
    .into_bytes();
    let first_lifter = b"#!/bin/sh\nprintf '+++ faber\\n'; cat\n".to_vec();
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path().join("home");
    let install = |bad_lifter_checksum| {
        local_install::install_github_using_release(
            &home,
            &spec,
            Options {
                force: false,
                allow_leaves: Vec::new(),
                build: Build::Prebuilt {
                    tag: "v1".to_owned(),
                },
                verify: None,
            },
            &json,
            asset(
                first_emitter.clone(),
                first_lifter.clone(),
                bad_lifter_checksum,
            ),
        )
    };
    let error = install(true).unwrap_err();
    assert!(error.contains("checksum mismatch"), "{error}");
    let emitter = home.join("emitters/faber-emit-odin");
    let lifter = home.join("lifters/faber-lift-wenyan");
    assert!(std::fs::symlink_metadata(&emitter).is_err());
    assert!(std::fs::symlink_metadata(&lifter).is_err());
    install(false).unwrap();
    let [package] = <[Listed; 1]>::try_from(listed(&home)).unwrap();
    assert_eq!(package.key, "language-pack");
    assert_eq!(package.roles, ["emitter", "lifter"]);
    assert_eq!(std::fs::read(&emitter).unwrap(), first_emitter);
    assert_eq!(std::fs::read(&lifter).unwrap(), first_lifter);

    // The update fetches both binaries again and uses the supplied capabilities verifier,
    // rather than compiling the source.
    let second_emitter = [first_emitter.as_slice(), b"# second emitter\n"].concat();
    let second_lifter = [first_lifter.as_slice(), b"# second lifter\n"].concat();
    let verified = counter();
    let options = || Options {
        force: true,
        allow_leaves: Vec::new(),
        build: Build::Injected(Box::new(|_, _| panic!("a prebuilt package never compiles"))),
        verify: Some(Box::new(move |_, target| {
            assert_eq!(target, "odin");
            verified.set(verified.get() + 1);
            Ok(())
        })),
    };
    local_install::update_github_using_release(
        &home,
        &package.key,
        &json,
        asset(second_emitter.clone(), second_lifter.clone(), false),
        options(),
    )
    .unwrap();
    assert_eq!(std::fs::read(&emitter).unwrap(), second_emitter);
    assert_eq!(std::fs::read(&lifter).unwrap(), second_lifter);
    let discovered = faber_cli::lift::discover_in("wenyan", &[home.join("lifters")]).unwrap();
    assert_eq!(discovered, lifter);
    let foreign = temp.path().join("source.wy");
    std::fs::write(&foreign, "main { print 42 }\n").unwrap();
    let lifted = faber_cli::lift::lift_source(
        &discovered,
        std::process::Stdio::from(std::fs::File::open(&foreign).unwrap()),
    )
    .unwrap();
    assert_eq!(lifted, b"+++ faber\nmain { print 42 }\n");
    #[cfg(feature = "hir-fhir")]
    {
        let document = radix_module::services::emit_portable_hir_document(
            &faber_cli::package::product_locale_base(),
            "lifted.fab",
            std::str::from_utf8(&lifted).unwrap(),
        )
        .unwrap();
        // Like the single-tier dispatcher, remove the prepared marker's digest on the wire.
        let (header, stamped) = document.text.split_once("\n+++ sexp hir ").unwrap();
        let (_, payload) = stamped.split_once('\n').unwrap();
        let prepared = temp.path().join("prepared.fab");
        std::fs::write(&prepared, format!("{header}\n+++ sexp hir\n{payload}")).unwrap();
        let output = std::process::Command::new(&emitter)
            .arg("emit")
            .stdin(std::fs::File::open(prepared).unwrap())
            .output()
            .unwrap();
        assert!(output.status.success(), "{:?}", output);
        assert_eq!(output.stdout, b"emitted");
    }
    assert_eq!(verified.get(), 1);
    assert_eq!(
        std::fs::read_dir(home.join("library-packages"))
            .unwrap()
            .count(),
        1
    );

    // A checksum failure for just the lifter must leave both active binaries untouched.
    let before = [
        std::fs::read_link(&emitter).unwrap(),
        std::fs::read_link(&lifter).unwrap(),
    ];
    let error = local_install::update_github_using_release(
        &home,
        &package.key,
        &json,
        asset(first_emitter, first_lifter, true),
        options(),
    )
    .unwrap_err();
    assert!(error.contains("checksum mismatch"), "{error}");
    assert_eq!(std::fs::read_link(&emitter).unwrap(), before[0]);
    assert_eq!(std::fs::read_link(&lifter).unwrap(), before[1]);
    // Without an asset transport a prebuilt package is refused, never recompiled in place.
    let error = local_install::update_github_using(&home, &package.key, &json).unwrap_err();
    assert_eq!(
        error,
        "prebuilt package update needs a release asset transport"
    );
    assert_eq!(std::fs::read(&emitter).unwrap(), second_emitter);
    assert_eq!(std::fs::read(&lifter).unwrap(), second_lifter);
    local_install::remove(&home, &package.key).unwrap();
    assert!(listed(&home).is_empty());
    assert!(std::fs::symlink_metadata(&emitter).is_err());
    assert!(std::fs::symlink_metadata(&lifter).is_err());
}
