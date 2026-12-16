//! End-to-end dependency-cycle diagnostics: a genuine mutual-overwrite cycle
//! reaches presentation as the localized `device_dependency_cycle` issue
//! family with the buffer and both kernel calls named, and chemistry's legal
//! sequential reuse stays admitted (the retained `alias-reuse-cycle` shape).

use super::*;
use radix::module::mir::LoweredMirUnit;

/// Lower a source package and hand the lowered unit to `run` (the
/// `with_inline_package` pattern of the device test surface). Construction
/// goes through `device_program_for_lowered_with_metadata` — the product
/// entry — so the admission path under test is the one the routes take.
fn with_cycle_package<R>(
    name: &str,
    source: &str,
    run: impl for<'a> FnOnce(&LoweredMirUnit<'a>, &std::path::PathBuf) -> R,
) -> Result<R, Vec<Diagnostic>> {
    let root = std::env::temp_dir().join(format!("faber-cycle-{}-{}", name, std::process::id()));
    std::fs::create_dir_all(root.join("src")).expect("temp fixture dir");
    let entry = root.join("src").join("probe.fab");
    std::fs::write(&entry, source).expect("write temp fixture");
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    let result = crate::test_support::with_lowered_package_mir(&config, &entry, |lowered| {
        run(lowered, &entry)
    });
    // The fixture tree is scratch: remove it when the case ends instead of
    // letting one directory per case accumulate in the temp dir.
    let _ = std::fs::remove_dir_all(&root);
    result
}

/// `react` reads `old` and writes `stage`, `finish` reads `stage` and writes
/// `old`, and `main` calls `react`, `finish`, `react` again: the second
/// `react` consumes the `old` that `finish` overwrote while `finish`
/// consumes `stage` from `react` — neither call can go first.
const MUTUAL_OVERWRITE_CYCLE: &str = r#"@ kernel
@ public
fn react(tensor<f32, [4]> old, mut tensor<f32, [4]> stage) → void {
    for from old at [i] thread lane let value {
        stage[[i]] ← value + 1.0
    }
}

@ kernel
@ public
fn finish(tensor<f32, [4]> stage, mut tensor<f32, [4]> old) → void {
    for from stage at [i] thread lane let value {
        old[[i]] ← value * 2.0
    }
}

main {
    mut tensor<f32, [4]> old ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    mut tensor<f32, [4]> stage ← tf32[4] {}
    react(old, mut stage)
    finish(stage, mut old)
    react(old, mut stage)
    print old.flatten()
}
"#;

/// Chemistry's retained legal shape: `react` reads `old`, then `finish`
/// overwrites it — a later write is never the earlier read's producer.
const LEGAL_SEQUENTIAL_REUSE: &str = r#"@ kernel
@ public
fn react(tensor<f32, [4]> old, mut tensor<f32, [4]> stage) → void {
    for from old at [i] thread lane let value {
        stage[[i]] ← value + 1.0
    }
}

@ kernel
@ public
fn finish(tensor<f32, [4]> stage, mut tensor<f32, [4]> old) → void {
    for from stage at [i] thread lane let value {
        old[[i]] ← value * 2.0
    }
}

main {
    mut tensor<f32, [4]> old ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    mut tensor<f32, [4]> stage ← tf32[4] {}
    react(old, mut stage)
    finish(stage, mut old)
    print old.flatten()
}
"#;

/// The arg value of `diagnostic`, when present.
fn arg_of(diagnostic: &Diagnostic, name: &str) -> Option<String> {
    diagnostic
        .args
        .iter()
        .find(|arg| arg.name == name)
        .map(|arg| arg.value.clone())
}

/// An installed reader pack by id (the workspace locale root).
fn pack(id: &str) -> radix::module::locale::LocalePack {
    let path = radix::module::locale::workspace_locale_pack_path(id);
    radix::module::locale::LocalePack::from_toml_path(path).expect("load pack")
}

/// A genuine mutual-overwrite cycle carries the code, the issue, the buffer
/// and both kernel calls through admission — never a flattened graph
/// sentence.
#[test]
fn a_real_dependency_cycle_names_code_buffer_and_both_calls() {
    let error = with_cycle_package("mutual-overwrite", MUTUAL_OVERWRITE_CYCLE, |lowered, _| {
        device_program_for_lowered_with_metadata(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
        )
        .expect_err("a mutual overwrite cycle must fail closed")
    })
    .expect("fixture lowers");
    let diagnostic = error
        .iter()
        .find(|diagnostic| {
            diagnostic.diagnostic_id
                == Some(radix::module::diagnostics::DiagnosticId::DeviceDependencyCycle)
        })
        .unwrap_or_else(|| panic!("expected a device_dependency_cycle diagnostic, got {error:?}"));
    assert_eq!(arg_of(diagnostic, "writer").as_deref(), Some("react"));
    assert_eq!(arg_of(diagnostic, "reader").as_deref(), Some("finish"));
    assert_eq!(
        arg_of(diagnostic, "buffer").as_deref(),
        Some("stage"),
        "the buffer is named in source terms: {diagnostic:?}"
    );
}

/// The cycle's calls resolve to physical lines of the entry file, and only
/// there: spans proven to sit in the entry function attach, everything else
/// stays unqualified rather than guessing a file.
#[test]
fn a_real_dependency_cycle_qualifies_entry_file_lines() {
    let error = with_cycle_package("cycle-lines", MUTUAL_OVERWRITE_CYCLE, |lowered, entry| {
        let mut diagnostics = device_program_for_lowered_with_metadata(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
        )
        .expect_err("a mutual overwrite cycle must fail closed");
        attach_dependency_cycle_locations(&mut diagnostics, entry);
        (diagnostics, entry.display().to_string())
    })
    .expect("fixture lowers");
    let (error, display) = error;
    let diagnostic = error
        .iter()
        .find(|diagnostic| {
            diagnostic.diagnostic_id
                == Some(radix::module::diagnostics::DiagnosticId::DeviceDependencyCycle)
        })
        .expect("the cycle diagnostic survives attachment");
    // `react(old, mut stage)` is the writing call on line 19 of the fixture;
    // `finish(stage, mut old)` reads on line 20. Both calls sit in `main`,
    // the entry function, so both are entry-file provenanced.
    let source = MUTUAL_OVERWRITE_CYCLE;
    let line_of = |needle: &str| -> u32 {
        1 + source
            .lines()
            .take_while(|line| !line.contains(needle))
            .count() as u32
    };
    let react_line = line_of("react(old, mut stage)");
    let finish_line = line_of("finish(stage, mut old)");
    assert_eq!(
        arg_of(diagnostic, "writer_at"),
        Some(format!("{display}:{react_line}")),
        "the writing call carries file and line: {diagnostic:?}"
    );
    assert_eq!(
        arg_of(diagnostic, "reader_at"),
        Some(format!("{display}:{finish_line}")),
        "the reading call carries file and line: {diagnostic:?}"
    );
    assert_eq!(
        diagnostic.file, display,
        "the primary location names the entry file: {diagnostic:?}"
    );
    assert_eq!(diagnostic.line, Some(react_line));
    assert!(
        diagnostic
            .source_line
            .as_deref()
            .is_some_and(|line| line.contains("react(")),
        "the primary location is the writing call's source line: {diagnostic:?}"
    );
}

/// Chemistry's legal sequential reuse (the retained `alias-reuse-cycle`
/// shape) stays admitted: a later overwrite of a read value is not a cycle.
#[test]
fn legal_sequential_reuse_stays_admitted() {
    let admitted = with_cycle_package("legal-reuse", LEGAL_SEQUENTIAL_REUSE, |lowered, _| {
        device_program_for_lowered_with_metadata(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
        )
        .expect("legal sequential reuse builds a device program")
        .expect("a device kernel is present")
    })
    .expect("fixture lowers");
    assert!(
        admitted.0.kernels.len() >= 2,
        "both kernels are admitted: {:?}",
        admitted.0.kernels
    );
}

/// The localized rows render the cycle in source terms: the pack row names
/// the buffer and both kernel calls, and the optional location fragments
/// carry the two `file:line` facts exactly when they are known.
#[test]
fn the_dependency_cycle_row_renders_in_both_known_and_unknown_location_forms() {
    let error = with_cycle_package("cycle-render", MUTUAL_OVERWRITE_CYCLE, |lowered, entry| {
        let mut diagnostics = device_program_for_lowered_with_metadata(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
        )
        .expect_err("a mutual overwrite cycle must fail closed");
        attach_dependency_cycle_locations(&mut diagnostics, entry);
        diagnostics.remove(0)
    })
    .expect("fixture lowers");

    let en = pack("en");
    let writer_at = arg_of(&error, "writer_at").expect("the writing call is located");
    let reader_at = arg_of(&error, "reader_at").expect("the reading call is located");
    let with_locations = radix::module::diagnostics::render_plain_with_pack(&error, &en)
        .expect("the en row renders")
        .to_owned();
    let cycle_code = radix::module::diagnostics::DiagnosticId::DeviceDependencyCycle.code();
    assert!(
        with_locations.starts_with(&format!(
            "error[{cycle_code}]: {writer_at}: these kernels depend on each other"
        )),
        "the header carries the code and the entry-file location: {with_locations}"
    );
    assert!(
        with_locations.contains("`react` writes and `finish` reads the same `stage`."),
        "the message names both kernels and the buffer: {with_locations}"
    );
    assert!(
        with_locations.contains(&format!("The write is at {writer_at}. "))
            && with_locations.contains(&format!("The read is at {reader_at}. ")),
        "the help carries both call locations: {with_locations}"
    );

    // Without the location facts the same row renders without the optional
    // fragments — no guessed file, no dangling sentence.
    let mut unlocated = error.clone();
    unlocated.args.retain(|arg| {
        !arg.name.ends_with("_span_start")
            && !arg.name.ends_with("_span_end")
            && arg.name != "writer_at"
            && arg.name != "reader_at"
    });
    unlocated.file.clear();
    unlocated.span = None;
    unlocated.line = None;
    unlocated.source_line = None;
    let without_locations = radix::module::diagnostics::render_plain_with_pack(&unlocated, &en)
        .expect("the en row renders")
        .to_owned();
    assert!(
        without_locations.starts_with(&format!(
            "error[{cycle_code}]: these kernels depend on each other"
        )),
        "no location, no guessed file: {without_locations}"
    );
    assert!(
        without_locations.contains("`react` writes and `finish` reads the same `stage`."),
        "the buffer fragment stays with its arg: {without_locations}"
    );
    assert!(
        !without_locations.contains("The write is at")
            && !without_locations.contains("The read is at"),
        "the location fragments vanish with their args: {without_locations}"
    );

    // The canonical Latin pack renders the same facts in Latin wording.
    let la = pack("la");
    let latin = radix::module::diagnostics::render_plain_with_pack(&unlocated, &la)
        .expect("the la row renders")
        .to_owned();
    assert!(
        latin.contains("hi nuclei inter se dependent") && latin.contains("eundem `stage`"),
        "the Latin row names the kernels and the buffer: {latin}"
    );
}
