//! Ledger MIR lowering and validation (need, unit L2c): a ledger
//! literal, index store and `length` method lower to the same MIR collection
//! operations as their map twins and pass MIR validation, without changing the
//! carrier shape. The runner's generic map carrier then executes the program;
//! a lowering failure would surface as a non-`Ok` error (an unsupported
//! lowering or an `invalid MIR` validation message) instead.
//!
//! The rest of this file's run-time ledger behaviour (length/has, insertion
//! order, update/remove/add, equality, printing) moved to
//! `corpus/behavior/ledger/`; this test stays because map iteration order is
//! not a value property, so its Rust-side sort has no corpus oracle.

use crate::codegen::Target;
use crate::driver::{Config, Session};
use crate::mir::{BufferHost, run_source};

fn session() -> Session {
    Session::new(Config::default().with_target(Target::HirTypeScript))
}

#[test]
fn ledger_run_map_unaffected() {
    let source = r#"+++
locale = "en"
+++
main {
    mut map<string, int> x ← { "b": 2, "a": 1, "c": 3 }
    for from x at [name] let count {
        print name
    }
}
"#;
    let mut host = BufferHost::default();
    match run_source(&session(), "ledger-run-map.fab", source, &mut host) {
        Ok(()) => {
            let mut keys = host.stdout_lines;
            keys.sort();
            assert_eq!(keys, ["a", "b", "c"]);
        }
        other => panic!("expected the map program to lower, validate and run, got {other:?}"),
    }
}
