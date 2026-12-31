use std::sync::OnceLock;

use super::{CorpusHooks, run_compile_worker_from, run_metal_worker_from, run_unified_worker_from};

#[test]
fn unregistered_corpus_worker_hooks_fail_closed() {
    let slot: OnceLock<CorpusHooks> = OnceLock::new();
    let metal = run_metal_worker_from(&slot);
    assert!(metal.is_err());
    let unified = run_unified_worker_from(&slot);
    assert!(unified.is_err());
    let compile = run_compile_worker_from(&slot, &[]);
    assert!(compile.is_err());
}
