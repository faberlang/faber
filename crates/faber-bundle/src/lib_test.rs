use faber_emitter_api::{
    EmitterError, InProcessPass, PassOutput, PassRequest, get_pass, register_pass_if_absent,
    registered_passes,
};

#[test]
fn bundle_register_passes_is_idempotent_and_preserves_existing_registrations() {
    struct TestBundlePass;
    impl InProcessPass for TestBundlePass {
        fn name(&self) -> &'static str {
            "faber-bundle-idempotent-pass-test"
        }

        fn capabilities_json(&self) -> Result<String, EmitterError> {
            Ok("{}".to_owned())
        }

        fn transform(&self, _: PassRequest<'_>) -> Result<PassOutput, EmitterError> {
            Ok(PassOutput::Unchanged)
        }
    }

    static TEST_PASS: TestBundlePass = TestBundlePass;
    assert!(register_pass_if_absent(&TEST_PASS));
    assert!(!register_pass_if_absent(&TEST_PASS));

    super::register_passes();
    super::register_passes();

    assert!(get_pass("faber-bundle-idempotent-pass-test").is_some());
    assert_eq!(
        registered_passes()
            .into_iter()
            .filter(|name| *name == "faber-bundle-idempotent-pass-test")
            .count(),
        1
    );
}
