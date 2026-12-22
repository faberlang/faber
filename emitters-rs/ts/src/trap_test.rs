//! The generated TypeScript trap helpers against the shared contract:
//! the raise shape, the fault-code class table, the whitespace set and the
//! abort-class selector (`crates/radix-runtime-contract/src/trap.rs`), plus
//! the source scan that keeps every Faber-raised throw on `__faberRaise`.

use super::trap_helpers;
use radix_runtime_contract::fault_codes::FAULT_CODES;
use radix_runtime_contract::trap::{self, TrapKind};
use std::collections::{HashMap, HashSet};

#[test]
fn generated_ts_trap_helpers_match_the_shared_trap_contract() {
    let generated = trap_helpers();
    assert!(
        generated
            .contains("function __faberRaise(text: string, cls: number, abort: boolean): Error {"),
        "generated TypeScript must spell the three-argument raise"
    );
    assert!(
        generated.contains(
            "Object.assign(new Error(text), { __faberTrap: true, __faberClass: cls, __faberAbortLine: abort })"
        ),
        "the raise must carry the shared tagged-Error shape the runtime package's `raise` produces"
    );
    assert!(
        generated.contains("const __faberAbortClassTable: Map<string, number> = new Map([\n"),
        "generated TypeScript must use a prototype-free string-to-number abort class table"
    );
    assert!(generated.contains("for (const ch of text) {"));
    assert!(generated.contains("return __faberAbortClassTable.get(code) ??"));
    let fallback = trap::exit_class(TrapKind::ProgramLogic);
    assert!(
        generated.contains(&format!("__faberAbortClassTable.get(code) ?? {fallback}")),
        "a lone code must fall back to the ProgramLogic class {fallback}"
    );
    assert!(generated.contains(&format!("  return {fallback};\n}}")));

    let table_text = generated
        .split_once("const __faberAbortClassTable: Map<string, number> = new Map([\n")
        .expect("generated abort class table")
        .1
        .split_once("]);\nconst __faberWhitespace")
        .expect("end of generated abort class table")
        .0;
    let table: HashMap<String, u8> = table_text
        .lines()
        .map(|line| {
            let (code, class) = line
                .trim()
                .trim_end_matches(',')
                .trim_start_matches('[')
                .trim_end_matches(']')
                .split_once(", ")
                .expect("table row key and class");
            (
                code.trim_matches('"').to_owned(),
                class.parse().expect("number class literal"),
            )
        })
        .collect();

    let whitespace_text = generated
        .split_once("const __faberWhitespace: Set<number> = new Set([")
        .expect("generated whitespace set")
        .1
        .split_once("]);\nfunction __faberAbortClass")
        .expect("end of generated whitespace set")
        .0;
    let whitespace: HashSet<u32> = whitespace_text
        .split(", ")
        .map(|scalar| scalar.parse().expect("decimal code-point literal"))
        .collect();
    let expected_whitespace: HashSet<u32> = (0..=char::MAX as u32)
        .filter(|value| char::from_u32(*value).is_some_and(char::is_whitespace))
        .collect();
    assert_eq!(whitespace, expected_whitespace);

    let expected_table: HashMap<String, u8> = FAULT_CODES
        .iter()
        .filter_map(|fault| {
            trap::fault_code_kind(fault.code)
                .map(|kind| (fault.code.to_owned(), trap::exit_class(kind)))
        })
        .collect();
    assert_eq!(table, expected_table);

    for fault in FAULT_CODES {
        for reason in [
            fault.code.to_owned(),
            format!("{} x", fault.code),
            format!("{}\u{1c}x", fault.code),
            format!("{}\u{85}x", fault.code),
            format!("{}\u{feff}x", fault.code),
        ] {
            let generated_class = generated_abort_class(&reason, &table, &whitespace);
            assert_eq!(
                generated_class,
                trap::abort_exit_class(&reason),
                "generated TypeScript selector disagrees for {reason:?}"
            );
        }
    }

    // An object literal would inherit `Object.prototype`, so a reason whose
    // first word spells a prototype member would select a function and break
    // the exit-status assignment; the table must be prototype-free.
    assert!(
        !generated.contains("Record<string, number> = {"),
        "the abort class table must not be an object literal:\n{generated}"
    );
    for reason in [
        "constructor failed",
        "toString failed",
        "hasOwnProperty failed",
        "__proto__ failed",
        "valueOf failed",
    ] {
        assert_eq!(
            trap::abort_exit_class(reason),
            trap::exit_class(TrapKind::ProgramLogic),
            "{reason:?} is not a registered fault code"
        );
        assert_eq!(
            generated_abort_class(reason, &table, &whitespace),
            trap::exit_class(TrapKind::ProgramLogic),
            "prototype member {reason:?} must fall back to the ProgramLogic class"
        );
    }
}

/// `trap::abort_exit_class` computed the way the generated
/// `__faberAbortClass` computes it: the first whitespace ends the code word,
/// a lone code (and any other reason) is the ProgramLogic class.
fn generated_abort_class(
    reason: &str,
    table: &HashMap<String, u8>,
    whitespace: &HashSet<u32>,
) -> u8 {
    let mut code = String::new();
    for ch in reason.chars() {
        if whitespace.contains(&(ch as u32)) {
            return table
                .get(&code)
                .copied()
                .unwrap_or_else(|| trap::exit_class(TrapKind::ProgramLogic));
        }
        code.push(ch);
    }
    trap::exit_class(TrapKind::ProgramLogic)
}

/// Every Faber-raised throw spells `__faberRaise`, never a bare `new Error`:
/// the source scan holds the raise contract over the backend's own sources
/// (tests excluded). The allowlist names the sites that may still spell the
/// native form; it is empty while none do.
#[test]
fn every_faber_raised_throw_spells_the_raise_helper() {
    const ALLOWLIST: &[(&str, &str)] = &[];
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut offenders: Vec<String> = Vec::new();
    for path in walk(&src) {
        let rel = path
            .strip_prefix(&src)
            .expect("path under src")
            .to_string_lossy()
            .to_owned();
        if path.file_name().is_some_and(|name| {
            let name = name.to_string_lossy();
            name.ends_with("_test.rs")
        }) {
            continue;
        }
        let text = std::fs::read_to_string(&path).expect("read source");
        for (line_no, line) in text.lines().enumerate() {
            if is_unapproved_native_throw(&rel, line, ALLOWLIST) {
                offenders.push(format!("{}:{}: {rel}", path.display(), line_no + 1));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "emitters must raise through `__faberRaise`, not `new Error`: {:?}",
        offenders
    );
}

fn is_unapproved_native_throw(path: &str, line: &str, allowlist: &[(&str, &str)]) -> bool {
    line.contains("throw new Error(")
        && !allowlist
            .iter()
            .any(|(file, site)| *file == path && line.contains(site))
}

#[test]
fn native_throw_scan_checks_helper_file_and_specific_allowlisted_sites() {
    let allowed = &[("trap.rs", "internal invariant")];
    assert!(is_unapproved_native_throw(
        "trap.rs",
        "throw new Error(\"unclassified\")",
        allowed
    ));
    assert!(!is_unapproved_native_throw(
        "trap.rs",
        "throw new Error(\"internal invariant\")",
        allowed
    ));
    assert!(is_unapproved_native_throw(
        "other.rs",
        "throw new Error(\"internal invariant\")",
        allowed
    ));
}

/// Runtime traps must use the tagged runtime raise shape as well: the entry
/// catch deliberately rethrows untagged native exceptions.
#[test]
fn runtime_native_throws_are_limited_to_known_sites() {
    const ALLOWLIST: &[(&str, &str)] = &[
        ("console.ts", "console write made no progress"),
        ("sermo.ts", "unsupported TypeScript channel route:"),
        (
            "sermo.ts",
            "TypeScript cannot synchronously read async handler route",
        ),
        (
            "lane_launch.ts",
            "lane publish references a buffer outside the launch roots",
        ),
        (
            "lane_launch.ts",
            "cannot determine module URL for worker_threads",
        ),
        ("lane_launch.ts", "unregistered node kernel:"),
        (
            "lane_launch.ts",
            "lane worker exited or failed unexpectedly",
        ),
        (
            "tensor.ts",
            "tensor flatten cannot escape unresolved shifted edges",
        ),
        ("tensor.ts", "tensor shift requires an unresolved edge view"),
        (
            "tensor.ts",
            "tensor shift offset rank differs from receiver rank",
        ),
        (
            "tensor.ts",
            "tensor edge resolution requires an unresolved edge descriptor",
        ),
        (
            "tensor.ts",
            "tensor materialize cannot escape unresolved shifted edges",
        ),
        ("tensor.ts", "tensor relu element type mismatch"),
    ];
    let runtime = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("runtime");
    let mut offenders = Vec::new();
    for entry in std::fs::read_dir(runtime).expect("runtime directory") {
        let path = entry.expect("runtime entry").path();
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if !name.ends_with(".ts") || name.ends_with(".test.ts") {
            continue;
        }
        let text = std::fs::read_to_string(&path).expect("read runtime source");
        for (line_no, line) in text.lines().enumerate() {
            if is_unapproved_native_throw(name, line, ALLOWLIST) {
                offenders.push(format!("{name}:{}", line_no + 1));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "untagged runtime throws: {offenders:?}"
    );
}

fn walk(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    let mut entries = std::fs::read_dir(dir)
        .expect("src directory")
        .flatten()
        .map(|entry| entry.path())
        .collect::<Vec<_>>();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            out.extend(walk(&path));
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            out.push(path);
        }
    }
    out
}

/// A native `TypeError` reaching the entry catch is rethrown untouched, and
/// the browser catch returns the trap class without touching `process`.
#[test]
#[ignore = "toolchain test: spawns node; run with scripta/toolchain-tests"]
fn node_rethrows_a_native_error_and_the_browser_catch_returns_its_class() {
    let Some(major) = node_major() else {
        eprintln!("skipped: no node on PATH");
        return;
    };
    if major < 24 {
        eprintln!("skipped: node {major} cannot strip types");
        return;
    }
    let node_report = crate::module::entry_fault_report(false, true);
    let browser_report = crate::module::entry_fault_report(true, true);
    let script = format!(
        "{}\nlet rethrown = \"\";\nfunction nodeCatch(): number {{\n  try {{ throw new TypeError(\"native boom\"); }} catch (__e: any) {{ {} }}\n}}\ntry {{ nodeCatch(); }} catch (err: any) {{\n  rethrown = err.constructor.name + \" tagged=\" + ((\"__faberTrap\" in err) || (\"__faberAbortLine\" in err));\n}}\nconsole.log(rethrown);\nfunction browserCatch(): number {{\n  try {{ throw __faberRaise(\"plain boom\", 70, false); }} catch (__e: any) {{ {} }}\n}}\nconsole.log(\"browser \" + browserCatch());\nfunction browserAbort(): number {{\n  try {{ throw __faberRaise(\"explicit boom\", 70, true); }} catch (__e: any) {{ {} }}\n}}\nconsole.log(\"browser-abort \" + browserAbort());\n",
        trap_helpers(),
        node_report,
        browser_report,
        browser_report,
    );
    let file = std::env::temp_dir().join(format!("faber-ts-trap-{}.ts", std::process::id()));
    std::fs::write(&file, &script).expect("write trap toolchain script");
    let output = std::process::Command::new("node")
        .arg(&file)
        .output()
        .expect("run node");
    let _ = std::fs::remove_file(&file);
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();
    assert!(output.status.success(), "node failed: {stderr}\n{script}");
    assert!(
        stdout.contains("TypeError tagged=false"),
        "a native TypeError must be rethrown, not rewritten:\n{stdout}"
    );
    assert!(
        stdout.contains("browser 70"),
        "the browser catch must return the trap class:\n{stdout}"
    );
    assert!(
        stdout.contains("browser-abort 70"),
        "the browser catch must return an abort's class too:\n{stdout}"
    );
    assert!(
        stderr.contains("error: plain boom") && stderr.contains("abort: explicit boom"),
        "the catch must word the raise by its abort flag:\n{stderr}"
    );
    assert!(
        !stderr.contains("native boom"),
        "the rethrown TypeError must keep Node's own reporting out of the generated report:\n{stderr}"
    );

    // A reason whose first word spells an `Object.prototype` member is no
    // fault code: an object-literal table would hand back a function, and
    // assigning that to Node's exit status throws a native TypeError instead
    // of taking the ProgramLogic class.
    let proto_script = format!(
        "{}\nfunction failableCatch(): number {{\n  try {{ throw {{ __faberFail: true, error: \"constructor failed\" }}; }} catch (__e: any) {{ {} }}\n}}\nconst __protoClass = failableCatch();\nconsole.log(\"failable \" + __protoClass + \" exitCode \" + (globalThis as any).process.exitCode);\n",
        trap_helpers(),
        node_report,
    );
    let proto_file =
        std::env::temp_dir().join(format!("faber-ts-trap-prototype-{}.ts", std::process::id()));
    std::fs::write(&proto_file, &proto_script).expect("write prototype-key script");
    let proto_output = std::process::Command::new("node")
        .arg(&proto_file)
        .output()
        .expect("run node");
    let _ = std::fs::remove_file(&proto_file);
    let proto_stdout = String::from_utf8_lossy(&proto_output.stdout).to_string();
    let proto_stderr = String::from_utf8_lossy(&proto_output.stderr).to_string();
    assert_eq!(
        proto_output.status.code(),
        Some(70),
        "a prototype-member reason must exit ProgramLogic, not throw:\n{proto_stderr}"
    );
    assert!(
        proto_stdout.contains("failable 70 exitCode 70"),
        "the fail arm must take the fallback class:\n{proto_stdout}"
    );
    assert!(
        proto_stderr.contains("error: constructor failed") && !proto_stderr.contains("TypeError"),
        "the fail arm must report the reason without a native TypeError:\n{proto_stderr}"
    );
}

fn node_major() -> Option<u32> {
    let output = std::process::Command::new("node")
        .arg("--version")
        .output()
        .ok()?;
    String::from_utf8(output.stdout)
        .ok()?
        .trim()
        .trim_start_matches('v')
        .split('.')
        .next()?
        .parse()
        .ok()
}
