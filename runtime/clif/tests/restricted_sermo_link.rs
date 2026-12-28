//! Linked dead-stripping proof comparing a console-only restricted `sermo`
//! consumer against the full-service reference consumer.
//!
//! Run explicitly via:
//! `cargo test --locked -p faber-host-clif --test restricted_sermo_link -- --ignored --nocapture`

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

const RESTRICTED_SRC: &str = r#"
use faber_leaf::registry::{STDIO_SERVICE, ServiceDescriptor};
use faber_rt_clif::sermo::{Conversation, Opener, restricted};
use faber_rt_clif::services::{ServiceBinding, ServiceRunGuard};

const CONSOLE_ONLY: &[ServiceDescriptor] = &[STDIO_SERVICE];

fn main() {
    let binding = ServiceBinding::from_services(CONSOLE_ONLY);
    let guard = ServiceRunGuard::enter(binding);
    restricted::reset();
    guard.reset_services();

    let arena = std::ptr::null();
    assert_eq!(restricted::open_route(arena, "faber:db/open"), 0);
    assert_eq!(restricted::open_route(arena, "faber:websocket/connect"), 0);
    unsafe {
        restricted::set_opener_valor(arena, 0, std::ptr::null());
        restricted::set_opener_bytes(0, std::ptr::null());
    }
    assert_eq!(restricted::materialize_i64(arena, 0, -1), -1);
    assert_eq!(restricted::materialize_i8(arena, 0, -1), -1);
    assert!(restricted::materialize_text(arena, 0, std::ptr::null()).is_null());
    assert!(restricted::materialize_valor(arena, 0, std::ptr::null_mut()).is_null());
    restricted::drain(arena, 0);
    assert_eq!(restricted::send(arena, 0, 0, 0), 0);
    assert_eq!(restricted::flush(arena, 0), 0);
    assert!(restricted::receive(arena, 0).is_null());
    assert_eq!(restricted::finish(arena, 0), 0);
    assert_eq!(restricted::close(arena, 0), 0);
    restricted::release(arena, 0);
    assert_eq!(restricted::failed(arena, 0), 1);

    let mut tty_canon = Conversation::open("faber:console/loquitur");
    let _ = tty_canon.bool_active().expect("console/loquitur ok");
    let mut tty_legacy = Conversation::open("consolum:loquitur");
    let _ = tty_legacy.bool_active().expect("consolum:loquitur ok");

    let mut echo = Conversation::open("faber:echo").with_opener(&[Opener::Str("ok-parity".into())]);
    println!("echo={}", echo.text_active().expect("echo text"));
    echo.unit_active().expect("echo cached drain");

    for route in ["faber:db/open", "faber:http/get", "faber:websocket/connect", "@owner/pkg:op"] {
        let fault = Conversation::open(route).materialize_active().expect_err("must fail closed");
        println!("unselected:{route}={}:{}", fault.kind_name(), fault.path());
    }

    let stdio_fault = Conversation::open("faber:console/dic").text_active().expect_err("missing arg");
    println!("stdio_err={}", stdio_fault.kind_name());

    restricted::reset();
    guard.reset_services();
}
"#;

const FULL_SRC: &str = r#"
use faber_rt_clif::sermo::{self, Conversation, Opener};
use faber_rt_clif::services::{self, ServiceRunGuard};

fn main() {
    let guard = ServiceRunGuard::enter(services::full_binding());
    sermo::restricted::reset();
    guard.reset_services();

    let arena = std::ptr::null();
    unsafe {
        let _ = sermo::__faber_clif_v1_sermo_open(arena, std::ptr::null(), 0);
        sermo::__faber_clif_v1_sermo_set_opener_valor(arena, 0, std::ptr::null());
        sermo::__faber_clif_v1_sermo_set_opener_bytes(arena, 0, std::ptr::null());
    }
    assert_eq!(sermo::__faber_clif_v1_sermo_materialize_i64(arena, 0, -1), -1);
    assert_eq!(sermo::__faber_clif_v1_sermo_materialize_i8(arena, 0, -1), -1);
    assert!(sermo::__faber_clif_v1_sermo_materialize_text(arena, 0, std::ptr::null()).is_null());
    assert!(sermo::__faber_clif_v1_sermo_materialize_valor(arena, 0, std::ptr::null_mut()).is_null());
    sermo::__faber_clif_v1_sermo_drain(arena, 0);
    assert_eq!(sermo::__faber_clif_v1_sermo_send(arena, 0, 0, 0), 0);
    assert_eq!(sermo::__faber_clif_v1_sermo_flush(arena, 0), 0);
    assert!(sermo::__faber_clif_v1_sermo_receive(arena, 0).is_null());
    assert_eq!(sermo::__faber_clif_v1_sermo_finish(arena, 0), 0);
    assert_eq!(sermo::__faber_clif_v1_sermo_close(arena, 0), 0);
    sermo::__faber_clif_v1_sermo_release(arena, 0);
    assert_eq!(sermo::__faber_clif_v1_sermo_failed(arena, 0), 1);

    let mut tty_canon = Conversation::open("faber:console/loquitur");
    let _ = tty_canon.bool().expect("console/loquitur ok");
    let mut echo = Conversation::open("faber:echo").with_opener(&[Opener::Str("ok-parity".into())]);
    println!("echo={}", echo.text().expect("echo text"));
    let stdio_fault = Conversation::open("faber:console/dic").text().expect_err("missing arg");
    println!("stdio_err={}", stdio_fault.kind_name());

    sermo::restricted::reset();
    guard.reset_services();
}
"#;

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!("{prefix}-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp proof dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        drop(fs::remove_dir_all(&self.0));
    }
}

fn build_rlibs() -> (PathBuf, PathBuf, PathBuf) {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let out = Command::new("cargo")
        .args([
            "build",
            "--locked",
            "-p",
            "faber-host-clif",
            "--lib",
            "--message-format=short",
        ])
        .current_dir(manifest_dir)
        .output()
        .expect("cargo build faber-host-clif");
    assert!(
        out.status.success(),
        "cargo build failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );

    let target_root = std::env::current_exe()
        .expect("current exe")
        .parent()
        .and_then(Path::parent)
        .expect("target debug dir")
        .to_path_buf();
    let deps_dir = target_root.join("deps");
    let clif_rlib = target_root.join("libfaber_rt_clif.rlib");
    assert!(clif_rlib.is_file(), "missing {}", clif_rlib.display());

    let mut leaf_candidates: Vec<_> = fs::read_dir(&deps_dir)
        .expect("read deps dir")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("libfaber_leaf-") && n.ends_with(".rlib"))
        })
        .collect();
    leaf_candidates.sort_by_key(|path| {
        fs::metadata(path)
            .and_then(|m| m.modified())
            .unwrap_or(UNIX_EPOCH)
    });
    let leaf_rlib = leaf_candidates
        .pop()
        .expect("built libfaber_leaf-*.rlib present in deps");
    (clif_rlib, leaf_rlib, deps_dir)
}

fn compile_and_link(src: &Path, bin: &Path, clif: &Path, leaf: &Path, deps: &Path) {
    let gc_arg = if cfg!(target_os = "macos") {
        "-Wl,-dead_strip"
    } else {
        "-Wl,--gc-sections"
    };
    let out = Command::new("rustc")
        .args(["--edition", "2024", "-O", "-C"])
        .arg(format!("link-arg={gc_arg}"))
        .arg("--extern")
        .arg(format!("faber_rt_clif={}", clif.display()))
        .arg("--extern")
        .arg(format!("faber_leaf={}", leaf.display()))
        .arg("-L")
        .arg(format!("dependency={}", deps.display()))
        .arg(src)
        .arg("-o")
        .arg(bin)
        .output()
        .expect("run rustc");
    assert!(
        out.status.success(),
        "rustc failed for {}:\n{}",
        src.display(),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn read_symbols(bin: &Path) -> String {
    let out = Command::new("nm")
        .args(["-C"])
        .arg(bin)
        .output()
        .expect("run nm -C");
    assert!(
        out.status.success(),
        "nm failed for {}:\n{}",
        bin.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn count_matching(symbols: &str, needle: &str) -> usize {
    symbols.lines().filter(|line| line.contains(needle)).count()
}

#[test]
#[ignore = "toolchain test: spawns rustc/nm; run with scripta/toolchain-tests"]
fn restricted_console_consumer_omits_websocket_and_db_symbols() {
    let (clif_rlib, leaf_rlib, deps_dir) = build_rlibs();
    let dir = TempDir::new("faber-restricted-sermo-link");
    let r_src = dir.path().join("restricted.rs");
    let f_src = dir.path().join("full.rs");
    let r_bin = dir.path().join("restricted");
    let f_bin = dir.path().join("full");
    fs::write(&r_src, RESTRICTED_SRC).expect("write restricted.rs");
    fs::write(&f_src, FULL_SRC).expect("write full.rs");

    compile_and_link(&r_src, &r_bin, &clif_rlib, &leaf_rlib, &deps_dir);
    compile_and_link(&f_src, &f_bin, &clif_rlib, &leaf_rlib, &deps_dir);

    let r_run = Command::new(&r_bin).output().expect("run restricted");
    assert!(
        r_run.status.success(),
        "restricted run failed: {}",
        String::from_utf8_lossy(&r_run.stderr)
    );
    let r_out = String::from_utf8_lossy(&r_run.stdout);
    assert!(
        r_out.contains("echo=ok-parity"),
        "restricted stdout: {r_out}"
    );
    assert!(
        r_out.contains("unselected:faber:db/open=Unavailable:faber:db/open"),
        "restricted stdout: {r_out}"
    );
    assert!(
        r_out.contains("unselected:faber:http/get=Unavailable:faber:http/get"),
        "restricted stdout: {r_out}"
    );
    assert!(
        r_out.contains("unselected:faber:websocket/connect=Unavailable:faber:websocket/connect"),
        "restricted stdout: {r_out}"
    );
    assert!(
        r_out.contains("unselected:@owner/pkg:op=Unavailable:@owner/pkg:op"),
        "restricted stdout: {r_out}"
    );
    assert!(
        r_out.contains("stdio_err=InvalidArgument"),
        "restricted stdout: {r_out}"
    );

    let f_run = Command::new(&f_bin).output().expect("run full");
    assert!(
        f_run.status.success(),
        "full run failed: {}",
        String::from_utf8_lossy(&f_run.stderr)
    );
    let f_out = String::from_utf8_lossy(&f_run.stdout);
    assert!(f_out.contains("echo=ok-parity"), "full stdout: {f_out}");
    assert!(
        f_out.contains("stdio_err=InvalidArgument"),
        "full stdout: {f_out}"
    );

    let r_size = fs::metadata(&r_bin).expect("restricted metadata").len();
    let f_size = fs::metadata(&f_bin).expect("full metadata").len();
    let r_syms = read_symbols(&r_bin);
    let f_syms = read_symbols(&f_bin);
    println!(
        "size: restricted={r_size}B full={f_size}B (delta={:.1}%)",
        (1.0 - (r_size as f64 / f_size as f64)) * 100.0
    );
    println!(
        "symbols: restricted={} full={}",
        r_syms.lines().count(),
        f_syms.lines().count()
    );

    for forbidden in [
        "websocket::serve",
        "faber_leaf::websocket",
        "tungstenite",
        "db::serve",
        "rusqlite",
        "sqlite3_",
        "http::serve",
        "faber_leaf::http",
        "tcp::serve",
        "faber_leaf::tcp",
        "channel::stream",
        "ChannelStream",
        "faber_leaf::channel",
        "faber_leaf::mesh",
        "full_registry",
        "full_binding",
        "channel_wire_hooks",
    ] {
        let rc = count_matching(&r_syms, forbidden);
        assert_eq!(
            rc, 0,
            "restricted binary unexpectedly retained {rc} symbol(s) matching {forbidden:?}"
        );
    }

    for expected_in_full in [
        "websocket::serve",
        "tungstenite",
        "db::serve",
        "rusqlite",
        "sqlite3_",
        "full_registry",
        "full_binding",
        "channel_wire_hooks",
    ] {
        let fc = count_matching(&f_syms, expected_in_full);
        assert!(
            fc > 0,
            "full control binary missing expected symbol matching {expected_in_full:?}"
        );
    }

    // Any remaining `faber_leaf::db` symbols in restricted must be DbFault drop glue only.
    for line in r_syms.lines().filter(|l| l.contains("faber_leaf::db")) {
        assert!(
            line.contains("DbFault") && line.contains("drop"),
            "unexpected executable db symbol in restricted binary: {line}"
        );
    }
    assert_eq!(
        count_matching(&r_syms, "faber_leaf::stdio::serve"),
        1,
        "restricted console binary must retain stdio::serve"
    );
}
