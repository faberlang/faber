use super::shake;
use wasmparser::{Parser, Payload, Validator};

#[test]
fn shake_preserves_start_exports_table_and_live_imports() {
    // The dead recursive component is the only caller of import 0. The
    // initializer and table entry have no direct callers.
    let bytes = wat::parse_str(
        r#"(module
        (type (func (param f64)))
        (type (func))
        (type (func (result i32)))
        (import "env" "dead" (func (type 0)))
        (import "env" "live" (func (type 1)))
        (table (export "table") 1 funcref)
        (memory (export "memory") 1)
        (data (i32.const 3) "abc")
        (func (type 1) call 2 f64.const 0 call 0)
        (func (type 1) call 1)
        (start 3)
        (func (type 2) i32.const 37)
        (elem (i32.const 0) func 4)
        (func (type 2) i32.const 0 call_indirect (type 2))
        (func (export "main") (type 2) call 5))"#,
    )
    .unwrap();
    let out = shake(&bytes).unwrap();
    Validator::new().validate_all(&out).unwrap();
    assert_eq!(shake(&out).unwrap(), out);
    let mut counts = (0, 0, 0);
    for section in Parser::new(0).parse_all(&out) {
        match section.unwrap() {
            Payload::TypeSection(s) => counts.0 = s.count(),
            Payload::ImportSection(s) => {
                let names: Vec<_> = s.into_imports().map(|i| i.unwrap().name).collect();
                assert_eq!(names, ["live"]);
                counts.1 = names.len();
            }
            Payload::FunctionSection(s) => counts.2 = s.count(),
            Payload::StartSection { func, .. } => assert_eq!(func, 1),
            Payload::DataSection(s) => {
                assert_eq!(s.into_iter().next().unwrap().unwrap().data, b"abc")
            }
            _ => {}
        }
    }
    assert_eq!(counts, (2, 1, 4));
}

#[test]
fn shake_keeps_exported_import_and_drops_dead_cycle() {
    let bytes = wat::parse_str(
        r#"(module
        (import "env" "unused" (func))
        (import "env" "kept" (func))
        (export "api" (func 1))
        (func call 3)
        (func call 2))"#,
    )
    .unwrap();
    let out = shake(&bytes).unwrap();
    Validator::new().validate_all(&out).unwrap();
    assert!(out.len() < bytes.len());
    assert!(out.windows(4).any(|s| s == b"kept"));
    assert!(!out.windows(6).any(|s| s == b"unused"));
}
