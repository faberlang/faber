use faber_emit_rust::{build::build_rust_document, emit_rust_document};
use std::{path::PathBuf, process::Command};

#[test]
fn guarded_loop_sources() {
    let Some(faber) = std::env::var_os("FABER")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".faber/bin/faber"))
        })
        .filter(|path| path.is_file())
    else {
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("loops.fab");
    std::fs::write(
        &input,
        r#"+++ toml
locale = "en"

+++ faber
fn ordinary(list<signed> ∪ none xs) → signed {
    if xs ⊨ none then return -1
    mut signed total ← 0
    for from xs let x { total ← total + x }
    return total
}
fn reassigned(list<signed> ∪ none input) → signed {
    mut list<signed> ∪ none xs ← input
    if xs ⊨ none then return -1
    mut signed total ← 0
    for from xs let x { total ← total + x }
    xs ← null
    return total
}
fn paired(list<signed> xs, list<signed> ∪ none ys) → signed {
    if ys ⊨ none then return -1
    if xs.length() ≢ ys.length() then return -2
    mut signed total ← 0
    for from xs with ys at [i] let x with y { total ← total + x + y + i }
    return total
}
main {
    assert reassigned([2, 3]) ≡ 5
    assert reassigned(null) ≡ -1
    assert ordinary(null) ≡ -1
    assert ordinary([]) ≡ 0
    assert ordinary([2, 3]) ≡ 5
    assert paired([], null) ≡ -1
    assert paired([], [1]) ≡ -2
    assert paired([], []) ≡ 0
    assert paired([2, 3], [4, 5]) ≡ 15
}
"#,
    )
    .unwrap();
    let output = Command::new(&faber)
        .args(["emit", "--target", "hir"])
        .arg(&input)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let invalid = dir.path().join("unguarded.fab");
    std::fs::write(&invalid, "+++ toml\nlocale = \"en\"\n\n+++ faber\nfn bad(list<signed> ∪ none xs) { for from xs let x { } }\n").unwrap();
    let rejected = Command::new(&faber)
        .args(["emit", "--target", "hir"])
        .arg(invalid)
        .output()
        .unwrap();
    assert!(
        !rejected.status.success(),
        "unguarded optional iteration must be rejected"
    );
    let hir = String::from_utf8(output.stdout).unwrap();
    let code = emit_rust_document(&hir).unwrap().code;
    assert!(code.contains("faber::Trap::Lockstep"), "{code}");
    let binary = build_rust_document(&hir).expect("type-check and build emitted Rust");
    let path = dir.path().join("loops");
    std::fs::write(&path, binary.bytes).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let output = Command::new(path).output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}
