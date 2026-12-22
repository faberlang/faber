use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

fn run_checked(cmd: &mut Command, label: &str) -> Output {
    let output = cmd
        .output()
        .unwrap_or_else(|err| panic!("failed to run {label}: {err}"));
    assert!(
        output.status.success(),
        "{label} failed ({}):\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

fn compile_faber_runtime(out_dir: &Path) {
    let runtime_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("runtime/Sources/FaberRuntime");
    let mut sources: Vec<PathBuf> = std::fs::read_dir(&runtime_dir)
        .expect("read FaberRuntime sources")
        .map(|entry| entry.expect("dir entry").path())
        .filter(|path| path.extension().and_then(|ext| ext.to_str()) == Some("swift"))
        .collect();
    sources.sort();
    assert!(!sources.is_empty(), "expected FaberRuntime Swift sources");

    let mut cmd = Command::new("swiftc");
    cmd.args([
        "-swift-version",
        "6",
        "-parse-as-library",
        "-emit-library",
        "-emit-module",
        "-module-name",
        "FaberRuntime",
        "-emit-module-path",
    ])
    .arg(out_dir.join("FaberRuntime.swiftmodule"))
    .arg("-o")
    .arg(out_dir.join("libFaberRuntime.dylib"))
    .args(&sources);
    run_checked(&mut cmd, "swiftc FaberRuntime");
}

fn compile_swift_library(rt_dir: &Path, lib_dir: &Path, module_name: &str, source: &Path) {
    let mut cmd = Command::new("swiftc");
    cmd.args(["-swift-version", "6", "-parse-as-library", "-I"])
        .arg(rt_dir)
        .arg("-L")
        .arg(rt_dir)
        .args([
            "-lFaberRuntime",
            "-emit-library",
            "-emit-module",
            "-module-name",
            module_name,
            "-emit-module-path",
        ])
        .arg(lib_dir.join(format!("{module_name}.swiftmodule")))
        .arg("-o")
        .arg(lib_dir.join(format!("lib{module_name}.dylib")))
        .arg(source);
    run_checked(&mut cmd, &format!("swiftc library {module_name}"));
}

fn compile_and_run_consumer(
    rt_dir: &Path,
    lib_dir: &Path,
    module_name: &str,
    consumer_src: &Path,
    bin_path: &Path,
) -> String {
    let mut build = Command::new("swiftc");
    build
        .args(["-swift-version", "6", "-parse-as-library", "-I"])
        .arg(rt_dir)
        .arg("-I")
        .arg(lib_dir)
        .arg("-L")
        .arg(rt_dir)
        .arg("-L")
        .arg(lib_dir)
        .arg("-Xlinker")
        .arg("-rpath")
        .arg("-Xlinker")
        .arg(rt_dir)
        .arg("-Xlinker")
        .arg("-rpath")
        .arg("-Xlinker")
        .arg(lib_dir)
        .args(["-lFaberRuntime", &format!("-l{module_name}"), "-o"])
        .arg(bin_path)
        .arg(consumer_src);
    run_checked(&mut build, &format!("swiftc consumer {module_name}"));

    let run = run_checked(
        &mut Command::new(bin_path),
        &format!("run consumer {module_name}"),
    );
    String::from_utf8(run.stdout).expect("UTF-8 stdout")
}

fn assert_consumer_rejected(rt_dir: &Path, lib_dir: &Path, consumer_src: &Path, label: &str) {
    let output = Command::new("swiftc")
        .args([
            "-swift-version",
            "6",
            "-parse-as-library",
            "-typecheck",
            "-I",
        ])
        .arg(rt_dir)
        .arg("-I")
        .arg(lib_dir)
        .arg(consumer_src)
        .output()
        .unwrap_or_else(|err| panic!("failed to run negative typecheck {label}: {err}"));
    assert!(
        !output.status.success(),
        "expected negative Swift 6 consumer `{label}` to fail Sendable check"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("does not conform to the 'Sendable' protocol"),
        "unexpected diagnostic for `{label}`:\n{stderr}"
    );
}

fn emit_single_library(hir: &str) -> String {
    let mut child = Command::new(env!("CARGO_BIN_EXE_faber-emit-swift"))
        .args(["emit", "-", "--library"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn faber-emit-swift");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(hir.as_bytes())
        .expect("write hir");
    let output = child.wait_with_output().expect("wait faber-emit-swift");
    assert!(
        output.status.success(),
        "single library emit failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).expect("UTF-8 swift")
}

#[test]
fn single_and_package_records_verify_sendable_in_swift6_consumers() {
    let temp = tempfile::tempdir().expect("tempdir");
    let rt_dir = temp.path().join("rt");
    std::fs::create_dir_all(&rt_dir).expect("create rt dir");
    compile_faber_runtime(&rt_dir);

    // 1. Single-file library emission + positive/negative Swift 6 consumers.
    let single_code = emit_single_library(include_str!("fixtures/sendable_record.hir"));
    assert!(
        single_code.contains("public struct __FaberRecord0: Sendable {"),
        "{single_code}"
    );
    assert!(
        single_code.contains("public struct __FaberRecord1: Sendable {"),
        "{single_code}"
    );
    assert!(
        single_code.contains("public struct __FaberRecord2 {"),
        "{single_code}"
    );
    assert!(
        single_code.contains("public struct __FaberRecord3 {"),
        "{single_code}"
    );
    assert!(!single_code.contains("@unchecked"), "{single_code}");
    assert!(
        !single_code.contains("nonisolated(unsafe)"),
        "{single_code}"
    );
    assert!(!single_code.contains("@MainActor"), "{single_code}");

    let single_src = temp.path().join("SummaryLib.swift");
    let single_lib = temp.path().join("single_lib");
    std::fs::create_dir_all(&single_lib).expect("create single lib dir");
    std::fs::write(&single_src, &single_code).expect("write SummaryLib.swift");
    compile_swift_library(&rt_dir, &single_lib, "SummaryLib", &single_src);

    let pos_single = temp.path().join("PosSingle.swift");
    std::fs::write(
        &pos_single,
        r#"import SummaryLib

actor Collector {
    func accept<T: Sendable>(_ value: T) -> T { value }
}

func requireSendable<T: Sendable>(_ value: T) -> T { value }

@main
struct App {
    static func main() async {
        let s = make_summary(name: "run", count: 7, ratio: 0.5, ok: true)
        let m = make_meta(unit: "ms", scale: 2.0)
        let collector = Collector()
        let s2 = await collector.accept(requireSendable(s))
        let m2 = await collector.accept(requireSendable(m))
        print("meta=" + String(describing: m2))
        print("name=" + s2.name)
        print("count=" + String(s2.count))
        print("ratio=" + String(s2.ratio))
        print("ok=" + String(s2.ok))
        print("order=" + s2.__faber_written_order.joined(separator: ","))
    }
}
"#,
    )
    .expect("write PosSingle.swift");
    let single_out = compile_and_run_consumer(
        &rt_dir,
        &single_lib,
        "SummaryLib",
        &pos_single,
        &temp.path().join("pos_single"),
    );
    assert_eq!(
        single_out,
        "meta={ unit = \"ms\", scale = 2.0 }\nname=run\ncount=7\nratio=0.5\nok=true\norder=name,count,ratio,ok,tags,scores,unique_tags,note,pair,meta\n"
    );

    let neg_class = temp.path().join("NegClass.swift");
    std::fs::write(
        &neg_class,
        r#"import SummaryLib

actor Collector {
    func accept<T: Sendable>(_ value: T) -> T { value }
}

func requireSendable<T: Sendable>(_ value: T) -> T { value }

@main
struct App {
    static func main() async {
        let bad = make_unsafe_class_record(value: 1)
        _ = await Collector().accept(requireSendable(bad))
    }
}
"#,
    )
    .expect("write NegClass.swift");
    assert_consumer_rejected(&rt_dir, &single_lib, &neg_class, "class field record");

    let neg_closure = temp.path().join("NegClosure.swift");
    std::fs::write(
        &neg_closure,
        r#"import SummaryLib

actor Collector {
    func accept<T: Sendable>(_ value: T) -> T { value }
}

func requireSendable<T: Sendable>(_ value: T) -> T { value }

@main
struct App {
    static func main() async {
        let bad = make_unsafe_closure_record()
        _ = await Collector().accept(requireSendable(bad))
    }
}
"#,
    )
    .expect("write NegClosure.swift");
    assert_consumer_rejected(&rt_dir, &single_lib, &neg_closure, "closure field record");

    // 2. Package-mode library emission + positive/negative Swift 6 consumers.
    let pkg_fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sendable-package");
    let pkg_emit = run_checked(
        Command::new(env!("CARGO_BIN_EXE_faber-emit-swift"))
            .arg("emit")
            .arg(&pkg_fixture)
            .arg("--library"),
        "package emit --library",
    );
    let pkg_code = String::from_utf8(pkg_emit.stdout).expect("UTF-8 package swift");
    assert!(pkg_code.contains("public enum Metrics {"), "{pkg_code}");
    assert_eq!(
        pkg_code
            .matches("public struct __FaberRecord0: Sendable {")
            .count(),
        2,
        "{pkg_code}"
    );
    assert!(
        pkg_code.contains("public struct __FaberRecord1 {"),
        "{pkg_code}"
    );
    assert!(!pkg_code.contains("@unchecked"), "{pkg_code}");
    assert!(!pkg_code.contains("nonisolated(unsafe)"), "{pkg_code}");
    assert!(!pkg_code.contains("@MainActor"), "{pkg_code}");

    let pkg_src = temp.path().join("SendablePkgLib.swift");
    let pkg_lib = temp.path().join("pkg_lib");
    std::fs::create_dir_all(&pkg_lib).expect("create pkg lib dir");
    std::fs::write(&pkg_src, &pkg_code).expect("write SendablePkgLib.swift");
    compile_swift_library(&rt_dir, &pkg_lib, "SendablePkgLib", &pkg_src);

    let pos_pkg = temp.path().join("PosPkg.swift");
    std::fs::write(
        &pos_pkg,
        r#"import SendablePkgLib

actor Collector {
    func accept<T: Sendable>(_ value: T) -> T { value }
}

func requireSendable<T: Sendable>(_ value: T) -> T { value }

@main
struct PkgApp {
    static func main() async {
        let s = Metrics.sample("pkg", 9, 0.75, true)
        let e = entry_summary(label: "entry", count: 4)
        let collector = Collector()
        let s2 = await collector.accept(requireSendable(s))
        let e2 = await collector.accept(requireSendable(e))
        print("sample=" + String(describing: s2))
        print("entry=" + String(describing: e2))
        print("tags=" + String(sibling_tag_count()))
    }
}
"#,
    )
    .expect("write PosPkg.swift");
    let pkg_out = compile_and_run_consumer(
        &rt_dir,
        &pkg_lib,
        "SendablePkgLib",
        &pos_pkg,
        &temp.path().join("pos_pkg"),
    );
    assert_eq!(
        pkg_out,
        "sample={ label = \"pkg\", count = 9, ratio = 0.75, ok = true, tags = [\"p\", \"q\"] }\nentry={ label = \"entry\", count = 4, note = none }\ntags=2\n"
    );

    let neg_pkg = temp.path().join("NegPkg.swift");
    std::fs::write(
        &neg_pkg,
        r#"import SendablePkgLib

actor Collector {
    func accept<T: Sendable>(_ value: T) -> T { value }
}

func requireSendable<T: Sendable>(_ value: T) -> T { value }

@main
struct PkgNegApp {
    static func main() async {
        let bad = Metrics.unsafe_hold(1)
        _ = await Collector().accept(requireSendable(bad))
    }
}
"#,
    )
    .expect("write NegPkg.swift");
    assert_consumer_rejected(&rt_dir, &pkg_lib, &neg_pkg, "package unsafe hold record");
}

#[test]
fn single_and_package_enums_and_unions_verify_sendable_in_swift6_consumers() {
    let temp = tempfile::tempdir().expect("tempdir");
    let rt_dir = temp.path().join("rt");
    std::fs::create_dir_all(&rt_dir).expect("create rt dir");
    compile_faber_runtime(&rt_dir);

    // 1. Single-file library emission for enums and tagged unions.
    let single_code = emit_single_library(include_str!("fixtures/sendable_enum.hir"));
    assert!(
        single_code.contains("public struct __FaberRecord0: Sendable {"),
        "{single_code}"
    );
    assert!(
        single_code.contains("public enum Color: Sendable {"),
        "{single_code}"
    );
    assert!(
        single_code.contains("public enum Event: Sendable {"),
        "{single_code}"
    );
    assert!(
        single_code.contains("public enum ParseFault: Error, Sendable {"),
        "{single_code}"
    );
    assert!(
        single_code.contains("public enum __U_textus_numerus: CustomStringConvertible, Sendable {"),
        "{single_code}"
    );
    assert!(single_code.contains("public enum Mixed {"), "{single_code}");
    assert!(
        single_code.contains("public enum Boxed<T> {"),
        "{single_code}"
    );
    assert!(
        single_code.contains("indirect public enum Expr {"),
        "{single_code}"
    );
    assert!(
        single_code.contains("public enum __U_numerus_Box: CustomStringConvertible {"),
        "{single_code}"
    );
    assert!(single_code.contains("public class Box {"), "{single_code}");
    assert!(!single_code.contains("@unchecked"), "{single_code}");
    assert!(
        !single_code.contains("nonisolated(unsafe)"),
        "{single_code}"
    );
    assert!(!single_code.contains("@MainActor"), "{single_code}");

    let single_src = temp.path().join("EnumLib.swift");
    let single_lib = temp.path().join("enum_single_lib");
    std::fs::create_dir_all(&single_lib).expect("create enum single lib dir");
    std::fs::write(&single_src, &single_code).expect("write EnumLib.swift");
    compile_swift_library(&rt_dir, &single_lib, "EnumLib", &single_src);

    let pos_single = temp.path().join("PosEnumSingle.swift");
    std::fs::write(
        &pos_single,
        r#"import EnumLib

actor Collector {
    func accept<T: Sendable>(_ value: T) -> T { value }
}

func requireSendable<T: Sendable>(_ value: T) -> T { value }

@main
struct App {
    static func main() async {
        let collector = Collector()
        let c = await collector.accept(requireSendable(make_color()))
        let ev = await collector.accept(requireSendable(make_event(label: "lat", count: 5, scale: 2.5)))
        let ch = await collector.accept(requireSendable(make_choice(as_text: true)))
        let either = await collector.accept(requireSendable(make_either(choice: ch)))
        let err = await collector.accept(requireSendable(ParseFault.Bad(reason: "oops")))
        let parsed = (try? parse_code(n: 9)) ?? -1
        print("color=" + String(describing: c))
        print("event=" + String(describing: ev))
        print("either=" + String(describing: either))
        print("choice=" + String(describing: ch))
        print("err=" + String(describing: err))
        print("parsed=" + String(parsed))
    }
}
"#,
    )
    .expect("write PosEnumSingle.swift");
    let single_out = compile_and_run_consumer(
        &rt_dir,
        &single_lib,
        "EnumLib",
        &pos_single,
        &temp.path().join("pos_enum_single"),
    );
    assert_eq!(
        single_out,
        "color=Color.Green\nevent=Event.Metric { label = \"lat\", count = 5, meta = { unit = \"ms\", scale = 2.5 } }\neither=Event.Either { choice = hi }\nchoice=hi\nerr=ParseFault.Bad { reason = \"oops\" }\nparsed=9\n"
    );

    for (label, filename, expr) in [
        ("mixed enum", "NegMixed.swift", "make_mixed(code: 1)"),
        (
            "unsafe tagged union",
            "NegUnsafeUnion.swift",
            "make_unsafe_choice(value: .numerus(1))",
        ),
        ("generic enum", "NegGenericEnum.swift", "make_boxed(v: 1)"),
        (
            "recursive enum",
            "NegRecursiveEnum.swift",
            "make_expr(v: 1)",
        ),
        ("reference class", "NegBoxClass.swift", "make_box(value: 1)"),
    ] {
        let neg_src = temp.path().join(filename);
        std::fs::write(
            &neg_src,
            format!(
                r#"import EnumLib

actor Collector {{
    func accept<T: Sendable>(_ value: T) -> T {{ value }}
}}

func requireSendable<T: Sendable>(_ value: T) -> T {{ value }}

@main
struct App {{
    static func main() async {{
        let bad = {expr}
        _ = await Collector().accept(requireSendable(bad))
    }}
}}
"#
            ),
        )
        .expect("write negative enum consumer");
        assert_consumer_rejected(&rt_dir, &single_lib, &neg_src, label);
    }

    // 2. Multi-module package library emission for enums and tagged unions.
    let pkg_fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sendable-enum-package");
    let pkg_emit = run_checked(
        Command::new(env!("CARGO_BIN_EXE_faber-emit-swift"))
            .arg("emit")
            .arg(&pkg_fixture)
            .arg("--library"),
        "enum package emit --library",
    );
    let pkg_code = String::from_utf8(pkg_emit.stdout).expect("UTF-8 enum package swift");
    assert!(pkg_code.contains("public enum Events {"), "{pkg_code}");
    assert!(
        pkg_code.contains("public enum Status: Sendable {"),
        "{pkg_code}"
    );
    assert!(
        pkg_code.contains("public enum Payload: Sendable {"),
        "{pkg_code}"
    );
    assert!(
        pkg_code.contains("public enum __U_textus_numerus: CustomStringConvertible, Sendable {"),
        "{pkg_code}"
    );
    assert!(pkg_code.contains("public enum MixedEvent {"), "{pkg_code}");
    assert!(
        pkg_code.contains("public enum __U_numerus_Hold: CustomStringConvertible {"),
        "{pkg_code}"
    );
    assert!(
        pkg_code.contains("public class Hold: CustomStringConvertible, Equatable {"),
        "{pkg_code}"
    );
    assert!(!pkg_code.contains("@unchecked"), "{pkg_code}");
    assert!(!pkg_code.contains("nonisolated(unsafe)"), "{pkg_code}");
    assert!(!pkg_code.contains("@MainActor"), "{pkg_code}");

    let pkg_src = temp.path().join("SendableEnumPkgLib.swift");
    let pkg_lib = temp.path().join("enum_pkg_lib");
    std::fs::create_dir_all(&pkg_lib).expect("create enum pkg lib dir");
    std::fs::write(&pkg_src, &pkg_code).expect("write SendableEnumPkgLib.swift");
    compile_swift_library(&rt_dir, &pkg_lib, "SendableEnumPkgLib", &pkg_src);

    let pos_pkg = temp.path().join("PosEnumPkg.swift");
    std::fs::write(
        &pos_pkg,
        r#"import SendableEnumPkgLib

actor Collector {
    func accept<T: Sendable>(_ value: T) -> T { value }
}

func requireSendable<T: Sendable>(_ value: T) -> T { value }

@main
struct PkgApp {
    static func main() async {
        let collector = Collector()
        let s1 = await collector.accept(requireSendable(Events.make_status()))
        let s2 = await collector.accept(requireSendable(entry_status()))
        let ch = await collector.accept(requireSendable(Events.make_choice(true)))
        let p1 = await collector.accept(requireSendable(Events.make_payload("p1", "s", 3.0, ch)))
        let p2 = await collector.accept(requireSendable(entry_payload(label: "p2", as_text: false)))
        print("s1=" + String(describing: s1))
        print("s2=" + String(describing: s2))
        print("p1=" + String(describing: p1))
        print("p2=" + String(describing: p2))
    }
}
"#,
    )
    .expect("write PosEnumPkg.swift");
    let pkg_out = compile_and_run_consumer(
        &rt_dir,
        &pkg_lib,
        "SendableEnumPkgLib",
        &pos_pkg,
        &temp.path().join("pos_enum_pkg"),
    );
    assert_eq!(
        pkg_out,
        "s1=Status.Active\ns2=Status.Active\np1=Payload.Sample { label = \"p1\", meta = { unit = \"s\", scale = 3.0 }, choice = pkg }\np2=Payload.Sample { label = \"p2\", meta = { unit = \"ms\", scale = 1.5 }, choice = 11 }\n"
    );

    for (label, filename, expr) in [
        (
            "package mixed enum",
            "NegPkgMixed.swift",
            "Events.make_mixed(1)",
        ),
        (
            "package unsafe union",
            "NegPkgUnsafeUnion.swift",
            "Events.make_unsafe_union(.numerus(1))",
        ),
    ] {
        let neg_src = temp.path().join(filename);
        std::fs::write(
            &neg_src,
            format!(
                r#"import SendableEnumPkgLib

actor Collector {{
    func accept<T: Sendable>(_ value: T) -> T {{ value }}
}}

func requireSendable<T: Sendable>(_ value: T) -> T {{ value }}

@main
struct PkgNegApp {{
    static func main() async {{
        let bad = {expr}
        _ = await Collector().accept(requireSendable(bad))
    }}
}}
"#
            ),
        )
        .expect("write negative package enum consumer");
        assert_consumer_rejected(&rt_dir, &pkg_lib, &neg_src, label);
    }
}
