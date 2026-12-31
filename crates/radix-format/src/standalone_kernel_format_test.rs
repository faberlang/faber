//! Regression tests for standalone `@ public` size-generic kernel formatting.
//!
//! The issue repro is a single file outside any manifest-backed package:
//! `faber check` admits its exported generic kernel template, so
//! `faber format --common` must admit it too, re-emit the kernel head, and
//! pass re-validation idempotently. A private generic kernel in the same
//! standalone shape stays fail-closed.

use crate::diagnostics::DiagnosticId;
use crate::driver::{Config, FormatStyle, Session, reemit_faber};
use crate::locale::{LocalePack, workspace_locale_pack_path};

const STANDALONE_PUBLIC_KERNEL: &str = r#"+++ toml
locale = "en"

+++ faber
@ public
kernel k<size N>(tensor<u32, [N]> dom, mut tensor<u32, [N]> out) → void {
    for from dom at [i] thread lane {
        out[[i]] ← i ↦ u32 ⊥ 0 ∷ u32
    }
}

main {
    pass
}
"#;

const STANDALONE_PRIVATE_KERNEL: &str = r#"+++ toml
locale = "en"

+++ faber
@ private
kernel k<size N>(tensor<u32, [N]> dom, mut tensor<u32, [N]> out) → void {
    for from dom at [i] thread lane {
        out[[i]] ← i ↦ u32 ⊥ 0 ∷ u32
    }
}

main {
    pass
}
"#;

fn common_session(pack: &LocalePack) -> Session {
    Session::new(
        Config::default()
            .with_resolved_locale_pack(pack.clone())
            .with_format_style(FormatStyle::Common),
    )
}

#[test]
fn common_format_admits_standalone_public_generic_kernel_idempotently() {
    let pack =
        LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("load locale pack");

    let first = reemit_faber(
        &common_session(&pack),
        &pack,
        "standalone-kernel.fab",
        STANDALONE_PUBLIC_KERNEL,
    );
    assert!(
        first.success(),
        "standalone @ public generic kernel must format under --common: {:?}",
        first.diagnostics
    );
    let emitted = first.output.expect("formatted output").code;
    assert!(
        emitted.contains("@ public"),
        "export annotation survives:\n{emitted}"
    );
    assert!(
        emitted.contains("kernel k<size N>"),
        "kernel head with size generic survives:\n{emitted}"
    );
    assert!(
        emitted.contains("i ↦ u32 ⊥ 0 ∷ u32"),
        "lane-body conversion stays explicit (collapsing to ↤ would fail E0884 re-validation):\n{emitted}"
    );

    let second = reemit_faber(
        &common_session(&pack),
        &pack,
        "standalone-kernel.fab",
        &emitted,
    );
    assert!(
        second.success(),
        "second --common pass must re-validate without E0001/E0049/E0884: {:?}",
        second.diagnostics
    );
    let reemitted = second.output.expect("second formatted output").code;
    assert_eq!(emitted, reemitted, "--common formatting must be idempotent");
}

#[test]
fn common_format_still_refuses_standalone_private_generic_kernel() {
    let pack =
        LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("load locale pack");

    let result = reemit_faber(
        &common_session(&pack),
        &pack,
        "standalone-kernel.fab",
        STANDALONE_PRIVATE_KERNEL,
    );
    assert!(
        !result.success(),
        "private generic kernel must stay refused"
    );
    assert!(
        result.output.is_none(),
        "refused formatting must not emit output"
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::KernelOrphanedAnnotation)),
        "refusal must keep the orphaned-annotation diagnostic: {:?}",
        result.diagnostics
    );
}
