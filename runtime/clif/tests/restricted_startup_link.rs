//! Reproducible object-level and linked dead-strip proof comparing restricted
//! startup (`run_program_restricted` with `RestrictedRunHooks::minimal()`)
//! against full startup (`run_program` with `services::full_binding()`).
//!
//! Run explicitly via:
//! `cargo test --locked -p faber-host-clif --test restricted_startup_link -- --ignored --nocapture`

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::process::Command;

// Unused here except for keeping the exact signature visible.
#[allow(dead_code)]
type _Incipit = unsafe extern "C" fn(*const c_void) -> i32;

const EMPTY_FULL: &str = r#"
unsafe extern "C" fn empty_incipit(_arena: *const std::ffi::c_void) -> i32 { 0 }
fn main() {
    let status = unsafe { faber_rt_clif::run_program(Vec::new(), empty_incipit) };
    std::process::exit(status);
}
"#;

const EMPTY_RESTRICTED: &str = r#"
unsafe extern "C" fn empty_incipit(_arena: *const std::ffi::c_void) -> i32 { 0 }
fn main() {
    let status = unsafe {
        faber_rt_clif::run_program_restricted(
            faber_rt_clif::RestrictedRunHooks::minimal(),
            Vec::new(),
            None,
            empty_incipit,
        )
    };
    std::process::exit(status);
}
"#;

const ARITH_FULL: &str = r#"
unsafe extern "C" fn arith_incipit(arena: *const std::ffi::c_void) -> i32 {
    faber_rt_clif::__faber_clif_v1_print_i64(arena.cast(), 0, 21 + 21);
    0
}
fn main() {
    let status = unsafe { faber_rt_clif::run_program(Vec::new(), arith_incipit) };
    std::process::exit(status);
}
"#;

const ARITH_RESTRICTED: &str = r#"
unsafe extern "C" fn arith_incipit(arena: *const std::ffi::c_void) -> i32 {
    faber_rt_clif::__faber_clif_v1_print_i64(arena.cast(), 0, 21 + 21);
    0
}
fn main() {
    let status = unsafe {
        faber_rt_clif::run_program_restricted(
            faber_rt_clif::RestrictedRunHooks::minimal(),
            Vec::new(),
            None,
            arith_incipit,
        )
    };
    std::process::exit(status);
}
"#;

const FORBIDDEN_MARKERS: &[&str] = &[
    "full_binding",
    "full_registry",
    "db::reset_handles",
    "rusqlite",
    "sqlite3",
    "InterruptHandle",
    "faber_leaf::process",
    "reset_conversations",
    "reset_producers",
    "sermo",
    "producer",
    "tungstenite",
    "websocket",
    "rustls",
    "faber_leaf::http",
];

struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ignored = std::fs::remove_dir_all(&self.0);
    }
}

fn locate_runtime_artifacts() -> (PathBuf, PathBuf) {
    let exe = std::env::current_exe().expect("current_exe");
    let deps_dir = exe.parent().expect("deps dir").to_path_buf();
    let profile_dir = deps_dir.parent().expect("profile dir").to_path_buf();
    let mut candidates: Vec<(std::time::SystemTime, PathBuf)> = std::fs::read_dir(&deps_dir)
        .expect("read deps dir")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| {
                    name.starts_with("libfaber_rt_clif-") && name.ends_with(".rlib")
                })
        })
        .filter_map(|path| {
            let modified = std::fs::metadata(&path).ok()?.modified().ok()?;
            Some((modified, path))
        })
        .collect();
    let direct_rlib = profile_dir.join("libfaber_rt_clif.rlib");
    if let Ok(modified) = std::fs::metadata(&direct_rlib).and_then(|m| m.modified()) {
        candidates.push((modified, direct_rlib));
    }
    candidates.sort_by_key(|(modified, _)| *modified);
    let rlib = candidates
        .pop()
        .map(|(_, path)| path)
        .expect("libfaber_rt_clif rlib not found in target deps");
    (deps_dir, rlib)
}

fn run_nm(path: &Path, args: &[&str]) -> String {
    let output = ["nm", "llvm-nm"]
        .iter()
        .find_map(|tool| Command::new(tool).args(args).arg(path).output().ok())
        .expect("nm or llvm-nm is required");
    assert!(
        output.status.success(),
        "nm failed on {}: {}",
        path.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn defined_lines(nm_output: &str) -> Vec<&str> {
    nm_output
        .lines()
        .filter(|line| {
            let mut fields = line.split_whitespace();
            fields
                .next()
                .is_some_and(|addr| addr.chars().all(|c| c.is_ascii_hexdigit()))
                && fields.next().is_some_and(|kind| kind != "U" && kind != "u")
        })
        .collect()
}

fn compile_and_measure(
    dir: &Path,
    deps_dir: &Path,
    rlib: &Path,
    name: &str,
    source: &str,
    restricted: bool,
    expected_stdout: &[u8],
) -> (u64, usize) {
    let src_path = dir.join(format!("{name}.rs"));
    let obj_path = dir.join(format!("{name}.o"));
    let bin_path = dir.join(name);
    std::fs::write(&src_path, source).expect("write fixture");

    let extern_arg = format!("faber_rt_clif={}", rlib.display());
    let dep_arg = format!("dependency={}", deps_dir.display());
    let obj_out = Command::new("rustc")
        .args(["--edition", "2024", "--crate-type", "bin", "--emit=obj"])
        .args(["-L", &dep_arg, "--extern", &extern_arg])
        .arg(&src_path)
        .arg("-o")
        .arg(&obj_path)
        .output()
        .expect("run rustc --emit=obj");
    assert!(
        obj_out.status.success(),
        "object compile failed for {name}: {}",
        String::from_utf8_lossy(&obj_out.stderr)
    );

    let obj_undef = run_nm(&obj_path, &["-C", "-u"]);
    println!("=== object {name}.o undefined relocations (faber/leaf/db/sqlite/sermo/producer) ===");
    for line in obj_undef.lines() {
        if line.contains("faber")
            || line.contains("sqlite")
            || line.contains("sermo")
            || line.contains("producer")
        {
            println!("  {line}");
        }
    }
    if restricted {
        assert!(
            !obj_undef.contains("faber_rt_clif::run_program\n")
                && !obj_undef.contains("full_binding")
                && !obj_undef.contains("full_registry")
                && !obj_undef.contains("db::reset_handles")
                && !obj_undef.contains("sqlite3")
                && !obj_undef.contains("reset_conversations")
                && !obj_undef.contains("reset_producers"),
            "restricted object {name}.o unexpectedly referenced full startup symbols:\n{obj_undef}"
        );
    }

    let gc_flag = if cfg!(target_os = "macos") {
        "-Wl,-dead_strip"
    } else {
        "-Wl,--gc-sections"
    };
    let link_out = Command::new("rustc")
        .args(["--edition", "2024", "--crate-type", "bin"])
        .args(["-C", &format!("link-arg={gc_flag}")])
        .args(["-L", &dep_arg, "--extern", &extern_arg])
        .arg(&src_path)
        .arg("-o")
        .arg(&bin_path)
        .output()
        .expect("run rustc link");
    assert!(
        link_out.status.success(),
        "link failed for {name}: {}",
        String::from_utf8_lossy(&link_out.stderr)
    );

    let run = Command::new(&bin_path).output().expect("run linked binary");
    assert!(
        run.status.success(),
        "{name} exited with {:?}: {}",
        run.status,
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(run.stdout, expected_stdout, "stdout mismatch for {name}");

    let bytes = std::fs::metadata(&bin_path).expect("metadata").len();
    let nm_all = run_nm(&bin_path, &["-C"]);
    let defined = defined_lines(&nm_all);
    println!(
        "=== linked {name}: bytes={bytes} defined_syms={} ===",
        defined.len()
    );

    let size_out = Command::new("size")
        .arg(if cfg!(target_os = "macos") {
            "-m"
        } else {
            "-A"
        })
        .arg(&bin_path)
        .output()
        .expect("run size");
    if size_out.status.success() {
        for line in String::from_utf8_lossy(&size_out.stdout).lines() {
            if line.contains("__text")
                || line.contains("__TEXT:")
                || line.contains("__DATA:")
                || line.contains(".text")
            {
                println!("  {line}");
            }
        }
    }

    for marker in FORBIDDEN_MARKERS {
        let count = defined.iter().filter(|line| line.contains(marker)).count();
        println!("  [{marker}]: {count}");
        if restricted {
            assert_eq!(
                count, 0,
                "restricted binary {name} retained forbidden marker `{marker}` ({count} symbols)"
            );
        } else {
            assert!(
                count > 0,
                "full control binary {name} unexpectedly missing control marker `{marker}`"
            );
        }
    }

    (bytes, defined.len())
}

#[test]
#[ignore = "toolchain test: spawns rustc and cc; run with scripta/toolchain-tests"]
fn restricted_startup_dead_strips_unused_db_sqlite_and_leaves() {
    let (deps_dir, rlib) = locate_runtime_artifacts();
    let tmp = TempDir(std::env::temp_dir().join(format!(
        "faber-restricted-startup-link-{}",
        std::process::id()
    )));
    std::fs::create_dir_all(&tmp.0).expect("create temp dir");

    let (empty_full_bytes, empty_full_syms) = compile_and_measure(
        &tmp.0,
        &deps_dir,
        &rlib,
        "empty_full",
        EMPTY_FULL,
        false,
        b"",
    );
    let (empty_rest_bytes, empty_rest_syms) = compile_and_measure(
        &tmp.0,
        &deps_dir,
        &rlib,
        "empty_restricted",
        EMPTY_RESTRICTED,
        true,
        b"",
    );
    let (arith_full_bytes, arith_full_syms) = compile_and_measure(
        &tmp.0,
        &deps_dir,
        &rlib,
        "arith_full",
        ARITH_FULL,
        false,
        b"42\n",
    );
    let (arith_rest_bytes, arith_rest_syms) = compile_and_measure(
        &tmp.0,
        &deps_dir,
        &rlib,
        "arith_restricted",
        ARITH_RESTRICTED,
        true,
        b"42\n",
    );

    println!(
        "DELTA empty: bytes {} -> {} ({:+} bytes), syms {} -> {} ({:+} syms)",
        empty_full_bytes,
        empty_rest_bytes,
        empty_rest_bytes.cast_signed() - empty_full_bytes.cast_signed(),
        empty_full_syms,
        empty_rest_syms,
        empty_rest_syms.cast_signed() - empty_full_syms.cast_signed(),
    );
    println!(
        "DELTA arith: bytes {} -> {} ({:+} bytes), syms {} -> {} ({:+} syms)",
        arith_full_bytes,
        arith_rest_bytes,
        arith_rest_bytes.cast_signed() - arith_full_bytes.cast_signed(),
        arith_full_syms,
        arith_rest_syms,
        arith_rest_syms.cast_signed() - arith_full_syms.cast_signed(),
    );
    assert!(empty_rest_bytes < empty_full_bytes);
    assert!(arith_rest_bytes < arith_full_bytes);
    assert!(empty_rest_syms < empty_full_syms);
    assert!(arith_rest_syms < arith_full_syms);
}
