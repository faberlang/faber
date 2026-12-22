//! Full analysis regressions for contiguous tensor windows.

use crate::test_support::{AnalyzedFixture, analyze_source_with_config};
use radix_diagnostics::DiagnosticId;
use radix_target::Target;

fn analyze(target: Target, source: &str) -> AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(target);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    analyze_source_with_config(source, config)
}

fn accepts(target: Target, source: &str) {
    let found = analyze(target, source);
    assert!(found.success(), "{source}\n{:?}", found.diagnostics);
}

fn rejects(target: Target, source: &str, id: DiagnosticId) {
    let found = analyze(target, source);
    assert!(
        found
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(id)),
        "{source}\nexpected {id:?}, got {:?}",
        found.diagnostics
    );
}

#[test]
fn window_scalar_read_keeps_symbolic_tail_and_only_changes_tensor_reads() {
    let symbolic = r"fn run<size R, size C>(tf32[4, R, C] t, signed row) → void {
    let tf32[R, C] w ← t[row]
    print w[[0, 0]]
}
main {}";
    for target in [Target::MirClif, Target::HirRust] {
        accepts(target, symbolic);
        for source in [
            "fn read(matrix<f32, [4, 2]> t, signed i) → f32 { return t[i] }\nmain {}",
            "fn write(mut tf32[4, 2] t, signed i) → void { t[i] ← 1.0 }\nmain {}",
        ] {
            rejects(target, source, DiagnosticId::TensorScalarIndexRank);
        }
        rejects(
            target,
            "fn read(tf32[4, 2] t) → void { print t[4] }\nmain {}",
            DiagnosticId::IndexProvablyOutOfBounds,
        );
    }
}

#[test]
fn window_mut_arguments_match_the_window_not_the_backing_shape() {
    let source = r"fn fill(mut tf32[2, 3] w, tf32[2, 3] k) → void { w ⇇ k }
fn run(mut tf32[4, 3] t, tf32[2, 3] k, signed i) → void {
    fill(mut t.slice<size 2>(i), k)
}
main {}";
    accepts(Target::MirClif, source);
    rejects(
        Target::MirClif,
        &source.replace("slice<size 2>", "slice<size 3>"),
        DiagnosticId::IncompatibleTensorIndex,
    );
    accepts(
        Target::MirClif,
        r"fn fill<size N, size D>(mut tf32[N, D] w, tf32[N, D] k) → void { w ⇇ k }
fn run<size N, size D>(mut tf32[8, D] t, tf32[N, D] k, signed i) → void {
    fill<size N, size D>(mut t.slice<size N>(i), k)
}
main {}",
    );
}

#[test]
fn windows_freeze_the_root_until_last_use_and_cannot_escape() {
    for (window, shape, index) in [("t[i]", "2", "0"), ("t.slice<size 2>(i)", "2, 2", "[0, 0]")] {
        let write = format!(
            "fn run(mut tf32[4, 2] t, tf32[2] k, signed i) → void {{\n    let tf32[{shape}] w ← {window}\n    t[0] ⇇ k\n    print w[{index}]\n}}\nmain {{}}"
        );
        rejects(Target::MirClif, &write, DiagnosticId::WriteWhileBorrowed);
        accepts(
            Target::MirClif,
            &write.replace(
                &format!("t[0] ⇇ k\n    print w[{index}]"),
                &format!("print w[{index}]\n    t[0] ⇇ k"),
            ),
        );
        let take = format!(
            "fn take(own tf32[4, 2] v) → void {{ print v[[0, 0]] }}\nfn run(own tf32[4, 2] t, signed i) → void {{\n    let tf32[{shape}] w ← {window}\n    take(own t)\n    print w[{index}]\n}}\nmain {{}}"
        );
        rejects(
            Target::MirClif,
            &take,
            DiagnosticId::CannotMoveWhileBorrowed,
        );
        for body in [
            format!("return {window}"),
            format!("let tf32[{shape}] w ← {window}\n    return w"),
        ] {
            let escape = format!(
                "fn run(tf32[4, 2] t, signed i) → tf32[{shape}] {{\n    {body}\n}}\nmain {{}}"
            );
            rejects(Target::MirClif, &escape, DiagnosticId::TensorViewEscape);
        }
    }
}

#[test]
fn window_copies_use_whole_backing_storage_and_view_values_remain_fresh() {
    let header = "fn run(mut tf32[4, 2] t, tf32[2] k) → void";
    for body in [
        "t[0] ⇇ t[1]",
        "let tf32[2] row ← t[1]\n    t[0] ⇇ row",
        "let tf32[4, 2] alias ← t\n    t[0] ⇇ alias[1]",
    ] {
        rejects(
            Target::MirClif,
            &format!("{header} {{\n    {body}\n}}\nmain {{}}"),
            DiagnosticId::CopyIntoAlias,
        );
    }
    accepts(
        Target::MirClif,
        &format!("{header} {{ t[0] ⇇ k }}\nmain {{}}"),
    );
    let saved = format!(
        "{header} {{\n    let tf32[2, 2] w ← t.slice<size 2>(0)\n    w[0] ⇇ k\n}}\nmain {{}}"
    );
    rejects(Target::MirClif, &saved, DiagnosticId::CopyIntoTargetView);
    rejects(
        Target::MirClif,
        &format!("{header} {{ t[[0 ‥ 4 step 2, 0 ‥ 2]][0] ⇇ k }}\nmain {{}}"),
        DiagnosticId::CopyIntoTargetView,
    );
    accepts(
        Target::MirClif,
        "fn run(mut tf32[4, 2] out, tf32[2, 2] src) → void { out.slice<size 2>(1) ⇇ src }\nmain {}",
    );
    rejects(
        Target::MirClif,
        "fn run(mut tf32[4, 2] out) → void { out.slice<size 2>(0) ⇇ out.slice<size 2>(2) }\nmain {}",
        DiagnosticId::CopyIntoAlias,
    );
    for body in [
        "out.view<tf32[2, 2]>() ⇇ src",
        "out.view<_>() ⇇ src",
        "out ⇇ out.view<tf32[2, 2]>()",
    ] {
        accepts(
            Target::MirClif,
            &format!("fn run(mut tf32[2, 2] out, tf32[2, 2] src) → void {{ {body} }}\nmain {{}}"),
        );
    }
}

#[test]
fn open_view_window_takes_its_tensor_type_from_the_copy_into_source() {
    // The inferred window spans the whole base once the source fixes its shape.
    accepts(
        Target::MirClif,
        "fn fill(mut tf32[4] out, tf32[2, 2] src) → void { out.view<_>() ⇇ src }\nmain {}",
    );
    // The source must still be a tensor of the base's own element count.
    rejects(
        Target::MirClif,
        "fn fill(mut tf32[4] out, signed n) → void { out.view<_>() ⇇ n }\nmain {}",
        DiagnosticId::TensorFormataHoleRequiresExpectedType,
    );
    rejects(
        Target::MirClif,
        "fn fill(mut tf32[4] out, tf32[3] src) → void { out.view<_>() ⇇ src }\nmain {}",
        DiagnosticId::TensorFormataElementCountMismatch,
    );
}

#[test]
fn window_mut_kernel_arguments_stay_exclusive() {
    let source = r"@ kernel
@ public
fn fill(mut tf32[2] dst, tf32[2] src) → void {
    dst ⇇ src
}

fn run(mut tf32[4, 2] t, tf32[2] k) → void {
    fill(mut t[0], k)
}

main {}";
    accepts(Target::MirClif, source);
    rejects(
        Target::MirClif,
        &source
            .replace("tf32[2] src)", "tf32[4, 2] src)")
            .replace("dst ⇇ src", "dst ⇇ src[0]")
            .replace(", k)", ", t)"),
        DiagnosticId::KernelArgumentOverlap,
    );
}

#[test]
fn writable_windows_retain_place_access_checks() {
    for expr in [
        "out.view<tf32[2, 2]>()",
        "out.view<_>()",
        "out.slice<size 2>(0)",
    ] {
        let source = format!(
            "fn fill(tf32[2, 2] k) → void {{\n    let tf32[2, 2] out ← empty\n    {expr} ⇇ k\n}}\nmain {{}}"
        );
        rejects(
            Target::MirClif,
            &source,
            DiagnosticId::CopyIntoTargetImmutable,
        );
        let source = format!(
            "fn write(mut tf32[2, 2] w, tf32[2, 2] k) → void {{ w ⇇ k }}\nfn run(ref tf32[2, 2] out, tf32[2, 2] k) → void {{\n    write(mut {expr}, k)\n}}\nmain {{}}"
        );
        rejects(
            Target::MirClif,
            &source,
            DiagnosticId::RefToMutOrOwnPosition,
        );
        let source = format!(
            "fn run(tf32[2, 2] out, tf32[2, 2] k) readonly → void {{\n    {expr} ⇇ k\n}}\nmain {{}}"
        );
        rejects(
            Target::MirClif,
            &source,
            DiagnosticId::ReadonlyMutationForbidden,
        );
    }
    let source = r"fn write(mut tf32[2, 2] w, tf32[2, 2] k) → void { w ⇇ k }
fn run(mut tf32[4] out, tf32[2, 2] k) → void {
    write(mut out.view<_>(), k)
}
main {}";
    accepts(Target::MirClif, source);
}

#[test]
fn ref_window_lends_the_root_while_later_arguments_evaluate() {
    let source = r"fn change(mut tf32[4, 2] t) → signed {
    t[[0, 0]] ← 1.0
    return 0
}
fn consume(ref tf32[2, 2] w, signed i) → void { print w[[0, i]] }
fn run(mut tf32[4, 2] t) → void {
    consume(ref t.slice<size 2>(0), change(mut t))
}
main {}";
    rejects(Target::MirClif, source, DiagnosticId::MutableBorrowConflict);
    accepts(
        Target::MirClif,
        &source.replace(
            "consume(ref t.slice<size 2>(0), change(mut t))",
            "let signed i ← change(mut t)
    consume(ref t.slice<size 2>(0), i)",
        ),
    );
}
