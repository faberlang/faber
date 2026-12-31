//! Test-suite wiring hub preserving integration `ir_cache/*_test.rs` modules that depend on `radix-program`.

#[path = "."]
mod diagnostic_replay_tests {
    #[allow(unused_imports)]
    use crate::ir_cache::diagnostic_replay::*;
    #[allow(unused_imports)]
    use crate::ir_cache::{CachedDiagnosticSpan, Sha256Hex};
    #[allow(unused_imports)]
    use radix_module::diagnostics::DiagnosticPhase;
    #[path = "diagnostic_replay_test.rs"]
    mod diagnostic_replay_test;
}

#[path = "."]
mod exact_hit_tests {
    #[allow(unused_imports)]
    use crate::ir_cache::exact_hit::*;
    #[path = "exact_hit_test.rs"]
    mod exact_hit_test;
}

#[path = "."]
mod import_contract_tests {
    #[allow(unused_imports)]
    use crate::ir_cache::import_contract::*;
    #[path = "import_contract_test.rs"]
    mod import_contract_test;
}

#[path = "."]
mod input_fingerprint_tests {
    #[allow(unused_imports)]
    use crate::ir_cache::STORE_SCHEMA_VERSION;
    #[allow(unused_imports)]
    use crate::ir_cache::input_fingerprint::*;
    #[path = "input_fingerprint_test.rs"]
    mod input_fingerprint_test;
}

#[path = "."]
mod store_v2_tests {
    #[allow(unused_imports)]
    use crate::ir_cache::store_v2::*;
    #[path = "store_v2_test.rs"]
    mod store_v2_test;
}
