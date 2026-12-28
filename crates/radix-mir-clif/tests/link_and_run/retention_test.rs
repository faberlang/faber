//! Linked retention measurement. `ChannelOpen` lowers to
//! `__faber_clif_v1_sermo_open`; materialization in runtime/clif/src/sermo.rs
//! calls faber_leaf::serve, whose LEAVES table references websocket::serve,
//! which imports tungstenite framing types. This is a static dependency path,
//! not proof that any particular Rust symbol survives optimization.
//!
//! Darwin uses `-dead_strip`, while Linux uses `--gc-sections` and system
//! libraries (see the shared linker harness). Sizes are informational only.
use super::*;

// Shrink-only category baseline, not a promise that either category survives.
const DETECTED_MARKERS: &[&str] = &["tungstenite", "websocket"];
const ALLOWED_MARKERS: &[&str] = &["tungstenite", "websocket"];

fn inspect(path: &Path, console: bool) {
    let nm = ["nm", "llvm-nm"]
        .iter()
        .find_map(|tool| Command::new(tool).arg("-C").arg(path).output().ok())
        .expect("nm or llvm-nm is required");
    assert!(
        nm.status.success(),
        "nm failed: {}",
        String::from_utf8_lossy(&nm.stderr)
    );
    let symbols = String::from_utf8(nm.stdout).expect("nm output is UTF-8");
    let defined: Vec<&str> = symbols
        .lines()
        .filter(|line| {
            let mut fields = line.split_whitespace();
            fields
                .next()
                .is_some_and(|address| address.chars().all(|c| c.is_ascii_hexdigit()))
                && fields.next().is_some_and(|kind| kind != "U" && kind != "u")
        })
        .collect();
    let has_symbol = |name: &str| {
        defined.iter().any(|line| {
            line.split_whitespace()
                .nth(2)
                .is_some_and(|symbol| symbol == name || symbol.strip_prefix('_') == Some(name))
        })
    };
    assert!(has_symbol("main"), "linked main missing");
    if console {
        assert!(
            has_symbol("__faber_clif_v1_sermo_open"),
            "console opener missing"
        );
    }
    for marker in DETECTED_MARKERS {
        println!(
            "{marker} retained: {}",
            defined
                .iter()
                .any(|line| line.to_ascii_lowercase().contains(marker))
        );
    }
    for line in &defined {
        let lower = line.to_ascii_lowercase();
        for marker in DETECTED_MARKERS {
            if lower.contains(marker) {
                assert!(
                    ALLOWED_MARKERS.contains(marker),
                    "unlisted retention marker {marker}: {line}"
                );
            }
        }
        if lower.contains("sermo")
            || lower.contains("faber_leaf")
            || ALLOWED_MARKERS.iter().any(|m| lower.contains(m))
        {
            println!("{line}");
        }
    }
    println!("total bytes: {}", std::fs::metadata(path).unwrap().len());
    let size = Command::new("size")
        .arg(if cfg!(target_os = "macos") {
            "-m"
        } else {
            "-A"
        })
        .arg(path)
        .output()
        .expect("size is required");
    assert!(
        size.status.success(),
        "size failed: {}",
        String::from_utf8_lossy(&size.stderr)
    );
    println!("sections:\n{}", String::from_utf8_lossy(&size.stdout));
}

#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn linked_runtime_retention() {
    let types = TypeTable::new();
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    for console in [false, true] {
        let statements = if console {
            vec![nota(MirOperand::Constant(MirConstant::Int(42)), unit)]
        } else {
            vec![]
        };
        let program = MirProgram {
            functions: vec![function(
                1,
                vec![],
                vec![],
                vec![],
                vec![block(0, statements, MirTerminatorKind::Return(None))],
                unit,
            )],
        };
        println!("fixture: {}", if console { "console" } else { "control" });
        let run = build_and_inspect(
            "retention",
            &program,
            &types,
            &Interner::new(),
            false,
            &radix_mir_clif::StructMeta::default(),
            |path| inspect(path, console),
        );
        assert!(
            run.status.success(),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
        assert_eq!(
            run.stdout,
            if console {
                b"42\n".as_slice()
            } else {
                b"".as_slice()
            }
        );
    }
}
