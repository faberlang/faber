use super::*;

struct MockEmitter;

impl InProcessEmitter for MockEmitter {
    fn target(&self) -> &'static str {
        "mock-test"
    }

    fn invoke(&self, args: &[String], stdin: &mut dyn Read) -> PluginOutput {
        if args.first().map(String::as_str) == Some("echo") {
            let mut buf = Vec::new();
            let _ = stdin.read_to_end(&mut buf);
            return PluginOutput::ok(buf);
        }
        PluginOutput::err(64, b"usage".to_vec())
    }
}

static MOCK: MockEmitter = MockEmitter;

#[test]
fn register_lookup_and_invoke_round_trip() {
    register(&MOCK);
    let emitter = get("mock-test").expect("registered mock emitter");
    assert!(registered_targets().contains(&"mock-test"));

    let out = invoke_bytes(emitter, &["echo".to_owned()], b"hello in-process");
    assert!(out.success());
    assert_eq!(out.stdout, b"hello in-process");
    assert!(out.stderr.is_empty());

    let bad = invoke_bytes(emitter, &["nope".to_owned()], b"");
    assert!(!bad.success());
    assert_eq!(bad.status, 64);
    assert_eq!(bad.stderr, b"usage");
}
