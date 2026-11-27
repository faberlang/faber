//! Praefixum exemplars re-emit for the Faber target with their implied `for
//! exclusive` ranges intact.
//!
//! Faber re-emission keeps authored constant forms (`keeps_authored_form`), so
//! qualification never evaluates `praefixum` bodies on these units and the
//! post-fold implied-range pruning in `praefixum::install_value` never runs.
//! The emitter restores `for exclusive N` from the presentation witnesses. A
//! pruned or lost witness would re-emit the meaning-identical explicit
//! zero-start range (`for range 0 ‥ N`), which the corpus-wide re-emit gate's
//! witness check cannot see; these cases pin the spelled form.

use crate::codegen::Target;
use crate::driver::reemit_faber;
use crate::driver::{Config, Session};
use crate::locale::LocalePack;
use std::path::Path;

fn pack(locale: &str) -> LocalePack {
    LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale))
        .unwrap_or_else(|err| panic!("installed {locale} pack should load: {err:?}"))
}

/// A corpus exemplum file, re-emitted for the Faber target through the same
/// `reemit_faber` workflow the corpus gate runs.
fn reemit_corpus(relative: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../")
        .join(relative);
    let source = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
    let session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_dev_locale_root(),
    );
    let result = reemit_faber(&session, &pack("en"), relative, &source);
    assert!(
        result.success(),
        "{relative} must re-emit for the Faber target:\n{:?}",
        result
            .diagnostics
            .iter()
            .map(|d| (d.code, d.issue(), d.args.clone()))
            .collect::<Vec<_>>()
    );
    result
        .output
        .expect("successful re-emit must carry output")
        .code
}

#[test]
fn module_constant_praefixum_reemits_its_implied_exclusive_range() {
    let emitted = reemit_corpus("corpus/reference/keyword/praefixum/praefixum.fab");
    assert!(
        emitted.contains("comptime"),
        "authored comptime bodies must survive Faber re-emission:\n{emitted}"
    );
    assert!(
        emitted.contains("for exclusive 8 let i"),
        "implied range witness must drive the spelled form:\n{emitted}"
    );
    assert!(
        !emitted.contains("range 0"),
        "no zero-start fallback may appear for a retained witness:\n{emitted}"
    );
}

#[test]
fn local_praefixum_reemits_its_implied_exclusive_range() {
    let emitted = reemit_corpus("corpus/reference/operator-group/praefixum/praefixum-local.fab");
    assert!(
        emitted.contains("comptime"),
        "authored comptime bodies must survive Faber re-emission:\n{emitted}"
    );
    assert!(
        emitted.contains("for exclusive 6 let i"),
        "implied range witness must drive the spelled form:\n{emitted}"
    );
    assert!(
        !emitted.contains("range 0"),
        "no zero-start fallback may appear for a retained witness:\n{emitted}"
    );
}
