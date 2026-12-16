use super::{printed_text, render_printed};
use radix_kir::build::expr::lit_f32;
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::param::Access;
use radix_kir::{KernelTier, Launch, ScalarType, Size, Target};
use std::path::{Path, PathBuf};
use std::process::Command;

#[test]
fn stable_kir_and_printer_text_include_the_owned_launch() {
    let _metal_emitter = crate::package::device_kernels_metal::replay::enter();
    let target = Target::metal();
    let mut k = KernelBuilder::new("fill");
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    k.store(out.at(radix_kir::Expr::u32(0)), lit_f32(2.0));
    let mut p = ProgramBuilder::new("fill", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let p = p.build();
    let dump = radix_kir::dump::dump(&p);
    assert!(dump.starts_with("program fill target=metal tier=default determinism=bounded\n"));
    assert!(dump.contains("launch workgroup=[1, 1, 1] grid=[1, 1, 1]"));
    #[cfg(feature = "mir-metal")]
    {
        let printed = super::print(&p, &target).unwrap();
        let text = render_printed(&printed);
        assert!(text.contains("launch kir_fill workgroup=[1, 1, 1] grid=[1, 1, 1]"));
        assert!(text.contains("kernel void kir_fill("));
        assert_eq!(text, printed_text(&p, &target));
    }
}

/// The test re-executes itself for one print of the lane corpus, writing it to
/// this path.
const PRINT_WORKER_ENV: &str = "FABER_KIR_LANE_PRINT_WORKER";

/// The corpus's lane package entries: a directory or file for every `.fab`
/// file that writes a `thread lane` kernel, found by its source text (the same
/// rule the lane parity harness uses).
fn lane_package_entries() -> Vec<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus");
    let mut found = Vec::new();
    let mut stack = vec![root];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|extension| extension == "fab")
                && std::fs::read_to_string(&path).is_ok_and(|text| text.contains("thread lane"))
            {
                found.push(path);
            }
        }
    }
    let mut entries: Vec<PathBuf> = found
        .into_iter()
        .map(|path| {
            let package_main = path.file_name().is_some_and(|name| name == "main.fab")
                && path
                    .parent()
                    .and_then(Path::file_name)
                    .is_some_and(|name| name == "src");
            if package_main {
                path.parent()
                    .and_then(Path::parent)
                    .expect("a package above src")
                    .to_path_buf()
            } else {
                path
            }
        })
        .collect();
    entries.sort();
    entries.dedup();
    entries
}

/// The KIR and printed text of every lane corpus kernel, in one process.
fn print_every_lane_kernel() -> String {
    let config =
        radix::module::Config::default().with_target(radix::module::codegen::Target::MirClif);
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus");
    let mut out = String::new();
    for entry in lane_package_entries() {
        let shown = entry.strip_prefix(&root).unwrap_or(&entry).display();
        out.push_str(&format!("=== {shown}\n"));
        match super::inspect(&config, &entry) {
            Ok(text) => out.push_str(&text),
            // A package that does not lower has no kernel to print; its
            // diagnostics are not part of the bytes under test.
            Err(_) => out.push_str("does not lower\n"),
        }
    }
    out
}

/// Print every lane corpus kernel in two processes and compare the bytes.
///
/// Fresh variable ids come from the loop's sorted set of lets, so a vectorized
/// walk dumps and prints the same text in every process; device artifacts are
/// reproducible and a target's module cache (keyed by source) can hit.
#[test]
#[ignore = "the corpus determinism run: prints every lane kernel twice; run explicitly"]
fn every_lane_kernel_prints_the_same_bytes_in_two_processes() {
    let scratch = std::env::temp_dir().join(format!("faber-kir-lane-print-{}", std::process::id()));
    std::fs::create_dir_all(&scratch).expect("scratch directory");
    let executable = std::env::current_exe().expect("test executable path");
    let mut prints = Vec::new();
    for pass in ["first", "second"] {
        let path = scratch.join(pass);
        let output = Command::new(&executable)
            .args(["lane_kernel_print_worker", "--ignored", "--nocapture"])
            .env(PRINT_WORKER_ENV, &path)
            .output()
            .expect("the test binary re-executes itself");
        assert!(
            output.status.success(),
            "the {pass} print failed:\n--- stdout\n{}\n--- stderr\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        prints.push(
            std::fs::read(&path)
                .unwrap_or_else(|error| panic!("the {pass} print was not written: {error}")),
        );
    }
    let _ = std::fs::remove_dir_all(&scratch);
    assert!(!prints[0].is_empty(), "no lane corpus kernel printed");
    assert!(
        String::from_utf8_lossy(&prints[0]).contains("extract("),
        "the print does not include a vectorized walk"
    );
    if prints[0] != prints[1] {
        let first = prints[0].split(|byte| *byte == b'\n');
        let second = prints[1].split(|byte| *byte == b'\n');
        let difference = first.zip(second).find(|(first, second)| first != second);
        let (first, second) = difference.unwrap_or((&[], &[]));
        panic!(
            "the two prints differ:\n--- first\n{}\n--- second\n{}",
            String::from_utf8_lossy(first),
            String::from_utf8_lossy(second)
        );
    }
}

/// The inspection dump of a fixture package whose single `main.fab` is
/// `source`, with only a `KIR refused` line absent from it asserted here.
fn inspect_source(source: &str) -> String {
    let root = tempfile::tempdir().expect("create the fixture package");
    std::fs::create_dir(root.path().join("src")).expect("create src");
    std::fs::write(
        root.path().join("faber.toml"),
        "[package]\nname = \"fault-slot\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
         [paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write the manifest");
    std::fs::write(root.path().join("src/main.fab"), source).expect("write the source");
    let config =
        radix::module::Config::default().with_target(radix::module::codegen::Target::MirClif);
    let dump = format!(
        "\n{}",
        super::inspect(&config, root.path()).expect("the inspection builds the device program")
    );
    assert!(!dump.contains("KIR refused"), "{dump}");
    for target in ["cranelift", "metal", "nvptx-sm80"] {
        let section = dump
            .split("\ntarget ")
            .find(|section| section.starts_with(target))
            .unwrap_or_else(|| panic!("the dump has no `{target}` section"));
        assert!(
            section.contains("\nprogram k"),
            "{target}: the kernel is missing from the dump: {section}"
        );
    }
    dump
}

/// A lane-grid kernel that throws a constant text lowers for the inspection:
/// the dump carries its fault-record slot instead of refusing the throw for
/// want of a recoverable site.
#[test]
fn a_throwing_lane_kernel_inspects_with_its_fault_slot() {
    let dump = inspect_source(
        r#"@ kernel
@ public
fn k<size H, size W>(tensor<f32, [H, W]> src, mut tensor<f32, [H, W]> dst) → void ⇥ string {
    for from src at [i, j] thread lane let x {
        if x ≺ 0.0 {
            throw "negative lane"
        }
        dst[[i, j]] ← x * 2.0
    }
}

main {
    mut tensor<f32, [3, 4]> src ← tf32[3, 4] {}
    mut tensor<f32, [3, 4]> dst ← tf32[3, 4] {}
    do all {
        k(src, mut dst)
    }
    catch err {
        print err
    }
}
"#,
    );
    // The throw is the fault-record site the body reports, not a refused form.
    assert!(dump.contains("fault code=0\n"), "{dump}");
}

/// The neighbouring single-lane route (a kernel with no `thread lane` loop)
/// carries the throw and the checked site the same way: slot 0 is the throw's
/// recoverable site, slot 1 the checked `panic` after it.
#[test]
fn a_throwing_single_lane_kernel_inspects_with_its_fault_and_checked_slots() {
    let dump = inspect_source(
        r#"@ kernel
@ public
fn k(tensor<f32, [4]> src, mut tensor<f32, [4]> dst) → void ⇥ string {
    let f32 low ← -1.0
    if src[0] ≺ low {
        panic "below range"
    }
    if src[0] ≺ 0.0 {
        throw "negative single lane"
    }
    dst[0] ← src[0] * 2.0
}

main {
    mut tensor<f32, [4]> src ← tf32[4] {}
    mut tensor<f32, [4]> dst ← tf32[4] {}
    do all {
        k(src, mut dst)
    }
    catch err {
        print err
    }
}
"#,
    );
    assert!(dump.contains("fault code=0\n"), "{dump}");
    assert!(dump.contains("fault code=1\n"), "{dump}");
}

#[test]
#[ignore = "child half of every_lane_kernel_prints_the_same_bytes_in_two_processes"]
fn lane_kernel_print_worker() {
    let Some(path) = std::env::var_os(PRINT_WORKER_ENV) else {
        return;
    };
    std::fs::write(path, print_every_lane_kernel()).expect("write the lane corpus print");
}

/// The package's device programs keep the selected profile through the canonical codec.
#[test]
fn kir_documents_round_trip_the_selected_target_profile() {
    let entry = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/product/kernel-scale-add");
    let config =
        radix::module::Config::default().with_target(radix::module::codegen::Target::MirClif);
    for target in [Target::metal(), Target::cranelift()] {
        let text = crate::package::kir_document::emit_documents(&config, &entry, &target.id.0)
            .unwrap_or_else(|diagnostics| panic!("{}: {diagnostics:?}", target.id));
        let body = text
            .strip_prefix("+++ toml\n\n+++ sexp kir\n")
            .and_then(|body| body.strip_suffix('\n'))
            .expect("IR-only .fab document with a final newline");
        let programs =
            radix_kir::program_codec::decode_programs(body).expect("decode KIR collection");
        assert!(programs.iter().all(|(_, embedded)| embedded == &target));
        assert_eq!(
            radix_kir::program_codec::encode_programs(&programs).unwrap(),
            body
        );
    }
}

/// AMDGCN `gfx942` omits `Feature::Float64`, so KIR document emission for
/// `--kir-target amdgcn` fails closed with `E0478` on `tensor<f64, [2]>`
/// kernels while admitting `tensor<f32, [2]>` kernels cleanly.
#[test]
fn amdgcn_kir_documents_refuse_f64_with_e0478_and_admit_f32() {
    use radix::module::diagnostics::DiagnosticId;
    use radix_kir::capability::Feature;

    let amd = Target::amdgcn_gfx942();
    let profile = amd.id.0.as_str();
    assert!(!amd.supports(Feature::Float64));

    let temp = tempfile::tempdir().expect("temporary source directory");
    let config =
        radix::module::Config::default().with_target(radix::module::codegen::Target::MirClif);

    let f64_entry = temp.path().join("f64_kernel.fab");
    std::fs::write(
        &f64_entry,
        concat!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n",
            "@ kernel\n",
            "@ public { }\n",
            "fn double_sq(tensor<f64, [2]> x) \u{2192} tensor<f64, [2]> {\n",
            "    return x \u{2299} x\n",
            "}\n",
        ),
    )
    .expect("write f64 source");
    let diagnostics = crate::package::kir_document::emit_documents(&config, &f64_entry, profile)
        .expect_err("amdgcn-gfx942 must fail closed on f64 kernel");
    let refusal = diagnostics
        .iter()
        .find(|d| d.diagnostic_id == Some(DiagnosticId::DeviceUnsupported))
        .unwrap_or_else(|| panic!("expected E0478 DeviceUnsupported, got {diagnostics:?}"));
    assert_eq!(refusal.effective_code(), Some("E0478"));
    assert_eq!(
        refusal
            .args
            .iter()
            .find(|arg| arg.name == "code")
            .map(|arg| arg.value.as_str()),
        Some("E_DEVICE_UNSUPPORTED")
    );
    assert_eq!(
        refusal
            .args
            .iter()
            .find(|arg| arg.name == "refusal")
            .map(|arg| arg.value.as_str()),
        Some("kir_document")
    );
    let reason = refusal
        .args
        .iter()
        .find(|arg| arg.name == "reason")
        .map(|arg| arg.value.as_str())
        .unwrap_or_default();
    assert!(
        reason.contains("f64") || reason.contains("float64") || reason.contains("Float64"),
        "expected f64 refusal reason, got: {reason}"
    );

    // Control: NVPTX advertises Feature::Float64 and admits the same f64 kernel.
    let nvptx = Target::nvptx_sm80();
    assert!(nvptx.supports(Feature::Float64));
    assert!(
        crate::package::kir_document::emit_documents(&config, &f64_entry, &nvptx.id.0).is_ok(),
        "nvptx-sm80 must still admit the same f64 kernel"
    );

    let f32_entry = temp.path().join("f32_kernel.fab");
    std::fs::write(
        &f32_entry,
        concat!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n",
            "@ kernel\n",
            "@ public { }\n",
            "fn float_sq(tensor<f32, [2]> x) \u{2192} tensor<f32, [2]> {\n",
            "    return x \u{2299} x\n",
            "}\n",
        ),
    )
    .expect("write f32 source");
    let text = crate::package::kir_document::emit_documents(&config, &f32_entry, profile)
        .unwrap_or_else(|diagnostics| panic!("f32 kernel must admit on amdgcn: {diagnostics:?}"));
    let body = text
        .strip_prefix("+++ toml\n\n+++ sexp kir\n")
        .and_then(|body| body.strip_suffix('\n'))
        .expect("IR-only .fab document with a final newline");
    let programs = radix_kir::program_codec::decode_programs(body).expect("decode KIR collection");
    assert!(!programs.is_empty());
    assert!(programs.iter().all(|(_, embedded)| embedded == &amd));
    assert!(
        programs
            .iter()
            .all(|(_, embedded)| !embedded.supports(Feature::Float64))
    );
}

/// Kernel assumptions may name only extents the kernel declares as
/// `Param::Extent` parameters: a static-shaped lane kernel and a run-time
/// sized one whose mut output shares the domain's size both lower shape facts
/// into their assumptions, and the validator walks every assumption's extent
/// references. The cited cases should print a Cranelift kernel program rather
/// than refusing an assumption that names an unknown extent.
#[test]
fn lane_kernel_assumptions_name_only_declared_extents() {
    let config =
        radix::module::Config::default().with_target(radix::module::codegen::Target::MirClif);
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference");
    for case in [
        "concept/dimension-peer/dimension-peer-kernel.fab",
        "concept/perf-lints/batch-host-sync.fab",
        "keyword/machina/region.fab",
    ] {
        let dump = super::inspect(&config, &root.join(case))
            .unwrap_or_else(|errors| panic!("{case}: the inspection failed: {errors:?}"));
        let padded = format!("\n{dump}");
        let section = padded
            .split("\ntarget ")
            .find(|section| section.starts_with("cranelift"))
            .unwrap_or_else(|| panic!("{case}: no `cranelift` section:\n{dump}"));
        assert!(
            !section.contains("KIR refused") && section.contains("\nprogram k"),
            "{case}: Cranelift did not print a kernel program:\n{section}"
        );
    }
}

/// One literal at every call site of a scalar-parameter kernel specializes
/// the emission: the dump keeps the kernel and its parameters but loses the
/// dead literal branches, and the fault record the entry `assert` wrote goes
/// away with them — no fault site, no `kir_fault_write` helper, no fault
/// buffer binding on Metal (the acceptance criterion of issue 13477).
#[test]
fn agreeing_scalar_literals_specialize_the_body_away_from_its_fault() {
    let dump = inspect_source(
        r#"@ kernel
@ public
fn branchy<size N>(tensor<f32, [N]> src, mut tensor<f32, [N]> dst, i32 bits, i32 group_size) → void {
    assert (bits ≡ 4 or bits ≡ 8) panic "branchy: bits"
    for from dst at [i] thread lane {
        let f32 x ← src[[i]]
        mut i32 stride ← 16
        if group_size ≡ 4 {
            stride ← 4
        }
        elif group_size ≡ 8 {
            stride ← 8
        }
        mut f32 out ← 0.0
        if bits ≡ 4 {
            out ← x * 1.0
        }
        elif bits ≡ 8 {
            out ← x * 2.0
        }
        else {
            out ← x * 3.0
        }
        let i32 wi ← (i ↦ i32) ∧ (stride - 1)
        dst[[i]] ← out + (wi ↦ f32)
    }
}

main {
    mut tensor<f32, [4]> src ← tf32[4] {}
    mut tensor<f32, [4]> dst ← tf32[4] {}
    do batch {
        branchy(src, mut dst, 4 ∷ i32, 4 ∷ i32)
        branchy(src, mut dst, 4 ∷ i32, 4 ∷ i32)
    }
    catch err {
        print err
    }
}
"#,
    );
    for target in ["metal", "nvptx-sm80", "cranelift"] {
        let section = format!(
            "\n{}",
            dump.split("\ntarget ")
                .find(|section| section.starts_with(target))
                .unwrap_or_else(|| panic!("the dump has no `{target}` section"))
        );
        assert!(
            section.contains("\nprogram k"),
            "{target}: the kernel is missing from the dump: {section}"
        );
        assert!(
            !section.contains("fault code="),
            "{target}: the specialized kernel still binds a fault record:\n{section}"
        );
        assert!(
            !section.contains("kir_fault_write"),
            "{target}: the specialized kernel still prints the fault helper:\n{section}"
        );
        assert!(
            !section.contains("== 8i64"),
            "{target}: the specialized kernel still carries the 8-bit branch:\n{section}"
        );
        assert!(
            !section.contains("== 16i64"),
            "{target}: the specialized kernel still carries the 16-group branch:\n{section}"
        );
    }
}

/// One call site passing a different literal keeps the generic kernel: the
/// runtime branches and the entry `assert`'s fault record stay, and the
/// agreeing parameter alone (the group size here) still specializes.
#[test]
fn a_disagreeing_literal_keeps_the_runtime_check_and_its_fault() {
    let dump = inspect_source(
        r#"@ kernel
@ public
fn branchy<size N>(tensor<f32, [N]> src, mut tensor<f32, [N]> dst, i32 bits, i32 group_size) → void {
    assert (bits ≡ 4 or bits ≡ 8) panic "branchy: bits"
    for from dst at [i] thread lane {
        let f32 x ← src[[i]]
        mut i32 stride ← 16
        if group_size ≡ 4 {
            stride ← 4
        }
        elif group_size ≡ 8 {
            stride ← 8
        }
        mut f32 out ← 0.0
        if bits ≡ 4 {
            out ← x * 1.0
        }
        elif bits ≡ 8 {
            out ← x * 2.0
        }
        else {
            out ← x * 3.0
        }
        let i32 wi ← (i ↦ i32) ∧ (stride - 1)
        dst[[i]] ← out + (wi ↦ f32)
    }
}

main {
    mut tensor<f32, [4]> src ← tf32[4] {}
    mut tensor<f32, [4]> dst ← tf32[4] {}
    do batch {
        branchy(src, mut dst, 4 ∷ i32, 4 ∷ i32)
        branchy(src, mut dst, 8 ∷ i32, 4 ∷ i32)
    }
    catch err {
        print err
    }
}
"#,
    );
    for target in ["metal", "nvptx-sm80", "cranelift"] {
        let section = format!(
            "\n{}",
            dump.split("\ntarget ")
                .find(|section| section.starts_with(target))
                .unwrap_or_else(|| panic!("the dump has no `{target}` section"))
        );
        assert!(
            section.contains("fault code=0\n"),
            "{target}: the generic kernel lost the entry assert's fault site:\n{section}"
        );
        // The disagreeing `bits` stays a parameter with its whole dispatch;
        // the agreeing `group_size` still specializes (no 16-group branch).
        assert!(
            section.contains("== 8i64"),
            "{target}: the generic kernel lost the 8-bit branch it must keep:\n{section}"
        );
        assert!(
            !section.contains("== 16i64"),
            "{target}: the agreeing group size did not specialize:\n{section}"
        );
    }
}

/// The dump groups device programs like each profile's execution image
/// (`shared_gemv_limit`/`group_options` build one program per distinct fold
/// limit): every profile's single-device image plans the shared-input GEMV
/// fold within its grid limit, so every profile dumps the fused single entry
/// and no profile dumps decomposed `__` product stages for it — the same shape
/// `device::image` launches per profile.
#[test]
fn dump_groups_the_shared_input_gemv_like_each_profile_image() {
    let root = tempfile::tempdir().expect("create the fixture package");
    let entry = root.path().join("shared_gemv.fab");
    std::fs::write(&entry, include_str!("shared_gemv_fixture.fab"))
        .expect("write the fixture source");
    let config =
        radix::module::Config::default().with_target(radix::module::codegen::Target::MirClif);
    let dump = format!(
        "\n{}",
        super::inspect(&config, &entry).expect("the inspection builds the device program")
    );
    assert!(!dump.contains("KIR refused"), "{dump}");

    // Each dumped kernel's program header names the kernel's entry, so the
    // header names in dump order are the entry list a target section shows.
    let programs = |target: &str| -> Vec<String> {
        let section = dump
            .split("\ntarget ")
            .find(|section| section.starts_with(target))
            .unwrap_or_else(|| panic!("the dump has no `{target}` section:\n{dump}"));
        section
            .lines()
            .filter_map(|line| line.strip_prefix("program "))
            .map(|header| {
                header
                    .split_whitespace()
                    .next()
                    .expect("a program header names its entry")
                    .to_owned()
            })
            .collect()
    };
    let targets = [
        "metal",
        "metal4",
        "cranelift",
        "nvptx-sm80",
        "amdgcn-gfx942",
        "wgsl",
    ];
    let all = targets
        .iter()
        .map(|target| programs(target))
        .collect::<Vec<_>>();
    assert!(
        all.windows(2).all(|pair| pair[0] == pair[1]),
        "the profiles dump different entry lists: {all:?}\n{dump}"
    );
    let entries = &all[0];
    // The fixture's kernels dump in ascending function order. Its `shared`
    // kernel is the one shared-input GEMV, so a fused dump lists it once
    // (`k5`) and a decomposed dump would list its two product stages instead
    // (`k5__0`, `k5__1`) — one program more, and a `__` suffix.
    assert_eq!(
        entries,
        &["k2", "k4", "k5", "k6", "k7"].map(str::to_owned),
        "the profiles do not dump one fused entry per contraction group: {entries:?}"
    );
    assert!(
        entries.iter().all(|name| !name.contains("__")),
        "a profile still dumps decomposed product stages: {entries:?}"
    );
}

#[test]
fn dump_decomposes_shared_input_gemv_past_wgsl_grid_limit() {
    let root = tempfile::tempdir().expect("create the fixture package");
    let entry = root.path().join("huge_shared_gemv.fab");
    std::fs::write(
        &entry,
        r#"
@ public
kernel huge_pair(tensor<f32, [5000000, 2]> a, tensor<f32, [5000000, 2]> b, tensor<f32, [2]> x, mut tensor<f32, [5000000]> y, mut tensor<f32, [5000000]> z) → void {
    y ⇇ a ⋅ x
    z ⇇ b ⋅ x
}

main {
    let tensor<f32, [5000000, 2]> a ← empty
    let tensor<f32, [5000000, 2]> b ← empty
    let tensor<f32, [2]> x ← empty
    mut tensor<f32, [5000000]> y ← empty
    mut tensor<f32, [5000000]> z ← empty
    huge_pair(a, b, x, mut y, mut z)
}
"#,
    )
    .expect("write fixture");
    let config =
        radix::module::Config::default().with_target(radix::module::codegen::Target::MirClif);
    let dump = format!(
        "\n{}",
        super::inspect(&config, &entry).expect("inspection succeeds")
    );
    assert!(!dump.contains("KIR refused"), "{dump}");
    let programs = |target: &str| -> Vec<String> {
        let section = dump
            .split("\ntarget ")
            .find(|section| section.starts_with(target))
            .unwrap_or_else(|| panic!("missing `{target}` section:\n{dump}"));
        section
            .lines()
            .filter_map(|line| line.strip_prefix("program "))
            .map(|header| header.split_whitespace().next().unwrap().to_owned())
            .collect()
    };
    assert_eq!(programs("nvptx-sm80"), vec!["k0"]);
    assert_eq!(programs("amdgcn-gfx942"), vec!["k0"]);
    assert_eq!(programs("wgsl"), vec!["k0__0", "k0__1"]);
}

#[test]
fn dump_fuses_generic_qkv_proj_on_nvptx_amdgcn_and_wgsl() {
    let _emitter = crate::package::device_kernels_cuda::replay::enter();
    let _amd_emitter = crate::package::device_kernels_amd::replay::enter();
    let _metal_emitter = crate::package::device_kernels_metal::replay::enter();
    let root = tempfile::tempdir().expect("create the fixture package");
    let entry = root.path().join("qkv_proj.fab");
    std::fs::write(
        &entry,
        r#"
@ public
kernel qkv_proj<size NQ, size NK, size K>(
    tensor<f32, [NQ, K]> wq,
    tensor<f32, [NK, K]> wk,
    tensor<f32, [NK, K]> wv,
    tensor<f32, [K]> x,
    mut tensor<f32, [NQ]> q,
    mut tensor<f32, [NK]> k,
    mut tensor<f32, [NK]> v
) → void {
    q ⇇ wq ⋅ x
    k ⇇ wk ⋅ x
    v ⇇ wv ⋅ x
}

main {
    let tensor<f32, [10, 7]> wq ← empty
    let tensor<f32, [5, 7]> wk ← empty
    let tensor<f32, [5, 7]> wv ← empty
    let tensor<f32, [7]> x ← empty
    mut tensor<f32, [10]> q ← empty
    mut tensor<f32, [5]> k ← empty
    mut tensor<f32, [5]> v ← empty
    qkv_proj(wq, wk, wv, x, mut q, mut k, mut v)
}
"#,
    )
    .expect("write fixture");
    let config =
        radix::module::Config::default().with_target(radix::module::codegen::Target::MirClif);
    let dump = format!(
        "\n{}",
        super::inspect(&config, &entry).expect("inspection succeeds")
    );
    assert!(!dump.contains("KIR refused"), "{dump}");
    let programs = |target: &str| -> Vec<String> {
        let section = dump
            .split("\ntarget ")
            .find(|section| section.starts_with(target))
            .unwrap_or_else(|| panic!("missing `{target}` section:\n{dump}"));
        section
            .lines()
            .filter_map(|line| line.strip_prefix("program "))
            .map(|header| header.split_whitespace().next().unwrap().to_owned())
            .collect()
    };
    for target in [
        "metal",
        "metal4",
        "cranelift",
        "nvptx-sm80",
        "amdgcn-gfx942",
        "wgsl",
    ] {
        assert_eq!(
            programs(target),
            vec!["k0"],
            "{target}: expected 1 fused qkv_proj launch"
        );
    }
    for profile in ["nvptx-sm80", "amdgcn-gfx942", "metal", "cranelift"] {
        let text = crate::package::kir_document::emit_documents(&config, &entry, profile)
            .unwrap_or_else(|diagnostics| panic!("{profile}: {diagnostics:?}"));
        let body = text
            .strip_prefix("+++ toml\n\n+++ sexp kir\n")
            .and_then(|body| body.strip_suffix('\n'))
            .expect("IR-only .fab document");
        let programs =
            radix_kir::program_codec::decode_programs(body).expect("decode KIR collection");
        assert_eq!(
            programs.len(),
            1,
            "{profile}: emit_documents must emit 1 fused qkv_proj program"
        );
    }
    #[cfg(feature = "device")]
    {
        let ptx = super::emit_ptx(&config, &entry).expect("emit_ptx succeeds");
        assert_eq!(
            ptx.matches(".visible .entry").count(),
            1,
            "emit_ptx must emit 1 fused qkv_proj entry:\n{ptx}"
        );
    }
}

#[test]
fn dump_decomposes_shared_input_gemv_past_wgsl_binding_limit() {
    let root = tempfile::tempdir().expect("create the fixture package");
    let entry = root.path().join("quad_shared_gemv.fab");
    std::fs::write(
        &entry,
        r#"
@ public
kernel quad_proj(
    tensor<f32, [8, 4]> w0,
    tensor<f32, [8, 4]> w1,
    tensor<f32, [8, 4]> w2,
    tensor<f32, [8, 4]> w3,
    tensor<f32, [4]> x,
    mut tensor<f32, [8]> y0,
    mut tensor<f32, [8]> y1,
    mut tensor<f32, [8]> y2,
    mut tensor<f32, [8]> y3
) → void {
    y0 ⇇ w0 ⋅ x
    y1 ⇇ w1 ⋅ x
    y2 ⇇ w2 ⋅ x
    y3 ⇇ w3 ⋅ x
}

main {
    let tensor<f32, [8, 4]> w0 ← empty
    let tensor<f32, [8, 4]> w1 ← empty
    let tensor<f32, [8, 4]> w2 ← empty
    let tensor<f32, [8, 4]> w3 ← empty
    let tensor<f32, [4]> x ← empty
    mut tensor<f32, [8]> y0 ← empty
    mut tensor<f32, [8]> y1 ← empty
    mut tensor<f32, [8]> y2 ← empty
    mut tensor<f32, [8]> y3 ← empty
    quad_proj(w0, w1, w2, w3, x, mut y0, mut y1, mut y2, mut y3)
}
"#,
    )
    .expect("write fixture");
    let config =
        radix::module::Config::default().with_target(radix::module::codegen::Target::MirClif);
    let dump = format!(
        "\n{}",
        super::inspect(&config, &entry).expect("inspection succeeds")
    );
    assert!(!dump.contains("KIR refused"), "{dump}");
    let programs = |target: &str| -> Vec<String> {
        let section = dump
            .split("\ntarget ")
            .find(|section| section.starts_with(target))
            .unwrap_or_else(|| panic!("missing `{target}` section:\n{dump}"));
        section
            .lines()
            .filter_map(|line| line.strip_prefix("program "))
            .map(|header| header.split_whitespace().next().unwrap().to_owned())
            .collect()
    };
    assert_eq!(programs("nvptx-sm80"), vec!["k0"]);
    assert_eq!(programs("amdgcn-gfx942"), vec!["k0"]);
    assert_eq!(programs("wgsl"), vec!["k0__0", "k0__1", "k0__2", "k0__3"]);
}
