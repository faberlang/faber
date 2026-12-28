//! End-to-end tests for struct literals and other temporary values passed to
//! `ref` parameters across library `faber test` links and `faber run` packages
//!.

use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};

#[path = "support/temp.rs"]
mod temp;
use temp::TempDir;

fn faber() -> Command {
    Command::new(env!("CARGO_BIN_EXE_faber-bare"))
}

fn write(path: &Path, contents: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent");
    }
    fs::write(path, contents).expect("write file");
}

#[test]
fn library_test_link_passes_struct_literal_to_ref_method_param() {
    let work = TempDir::new("faber-ref-param-lib-test", "issue-2966");
    let lib = work.join("pl");
    write(
        &lib.join("faber.toml"),
        r#"[package]
name = "pl"
version = "0.1.0"
edition = "balbus"

[library]
provider = "pl"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["rust", "ts"]
"#,
    );
    write(
        &lib.join("src/store.fab"),
        r#"+++ toml
locale = "en"

+++ faber
@ public
class Handle {
    mut signed index
}

@ public
class Store {
    mut list<signed> items

    fn at(ref Handle handle, signed fallback) → signed {
        if handle.index ≽ self.items.length() then return fallback
        return self.items[handle.index]
    }

    fn first() → signed {
        return self.at(Handle {index = 0}, -1)
    }
}

+++ faber test
import from "pl:store"

describe "store" {
    test "first" {
        let store.Store s ← store.Store {items = [7]}
        assert s.first() ≡ 7
    }
}
"#,
    );

    let output = faber()
        .arg("test")
        .arg(&lib)
        .arg("--library-home")
        .arg(&*work)
        .stdin(Stdio::null())
        .output()
        .expect("run faber test on library package");
    assert!(
        output.status.success(),
        "faber test failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("1 passed; 0 failed; 0 blocked"),
        "expected passing test summary, got:\n{}",
        String::from_utf8_lossy(&output.stdout)
    );
}

#[test]
fn faber_run_passes_struct_literal_to_imported_ref_method_and_function_params() {
    let work = TempDir::new("faber-ref-param-run", "issue-2966");
    let lib = work.join("pl");
    write(
        &lib.join("faber.toml"),
        r#"[package]
name = "pl"
version = "0.1.0"
edition = "balbus"

[library]
provider = "pl"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["rust", "ts"]
"#,
    );
    write(
        &lib.join("src/math.fab"),
        r#"+++ toml
locale = "en"

+++ faber
@ public
class Color {
    let f64 r
    let f64 g
    let f64 b

    fn lerp(ref Color other, f64 t) → Color {
        return Color {
            r = self.r + (other.r - self.r) * t,
            g = self.g + (other.g - self.g) * t,
            b = self.b + (other.b - self.b) * t
        }
    }
}

@ public
fn red_channel(ref Color c) → f64 {
    return c.r
}
"#,
    );

    let app = work.join("app");
    write(
        &app.join("faber.toml"),
        r#"[package]
name = "app"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"
"#,
    );
    write(
        &app.join("src/helper.fab"),
        r#"+++ toml
locale = "en"

+++ faber
import from "pl:math"

@ public
fn green_channel(ref math.Color c) → f64 {
    return c.g
}

@ public
fn greet_len(ref string text) → signed {
    return text.length()
}
"#,
    );
    write(
        &app.join("src/main.fab"),
        r#"+++ toml
locale = "en"

+++ faber
import from "pl:math"
import from "./helper"

main {
    let _ c ← math.Color {r = 0.0, g = 0.0, b = 0.0}.lerp(math.Color {r = 1.0, g = 0.5, b = 0.25}, 0.5)
    print c.r
    print c.g
    print c.b
    print math.red_channel(math.Color {r = 0.75, g = 0.0, b = 0.0})
    print helper.green_channel(math.Color {r = 0.0, g = 0.25, b = 0.0})
    print helper.greet_len("world")
    let (ref math.Color) → f64 read_b ← fn (ref math.Color col) → f64 ∴ col.b
    print read_b(math.Color {r = 0.0, g = 0.0, b = 0.125})
}
"#,
    );

    let output = faber()
        .arg("run")
        .arg(app.join("src/main.fab"))
        .arg("--library-home")
        .arg(&*work)
        .stdin(Stdio::null())
        .output()
        .expect("run faber run on app");
    assert!(
        output.status.success(),
        "faber run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        "0.5\n0.25\n0.125\n0.75\n0.25\n5\n0.125\n"
    );
}

#[test]
fn corpus_product_ref_param_struct_literal_runs_library_tests_and_corpus_case() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root");
    let fixture = repo_root.join("corpus/product/ref-param-struct-literal");
    let libhome = fixture.join("libhome");
    let lib = libhome.join("pl");

    let lib_test = faber()
        .arg("test")
        .arg(&lib)
        .arg("--library-home")
        .arg(&libhome)
        .stdin(Stdio::null())
        .output()
        .expect("run faber test on corpus library fixture");
    assert!(
        lib_test.status.success(),
        "corpus library faber test failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&lib_test.stdout),
        String::from_utf8_lossy(&lib_test.stderr)
    );
    assert!(
        String::from_utf8_lossy(&lib_test.stdout).contains("1 passed; 0 failed; 0 blocked"),
        "expected passing library test summary, got:\n{}",
        String::from_utf8_lossy(&lib_test.stdout)
    );

    let corpus_run = faber()
        .args([
            "corpus",
            "corpus/product",
            "--target",
            "clif-jit",
            "--filter",
            "ref-param-struct-literal",
        ])
        .current_dir(repo_root)
        .stdin(Stdio::null())
        .output()
        .expect("run faber corpus on ref-param-struct-literal");
    assert!(
        corpus_run.status.success(),
        "faber corpus failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&corpus_run.stdout),
        String::from_utf8_lossy(&corpus_run.stderr)
    );
    let corpus_stdout = String::from_utf8_lossy(&corpus_run.stdout);
    assert!(
        corpus_stdout.contains(r#""case":"ref-param-struct-literal""#)
            && corpus_stdout.contains(r#""status":"pass""#)
            && corpus_stdout.contains(r#""passed":2"#)
            && corpus_stdout.contains(r#""cases":1"#)
            && corpus_stdout.contains(r#""failed":0"#),
        "expected passing corpus JSON summary, got:\n{corpus_stdout}"
    );
}
