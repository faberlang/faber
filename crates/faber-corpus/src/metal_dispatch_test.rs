use super::*;

#[test]
fn requires_passing_cases_on_both_schedules_and_parity() {
    let pass = [CaseVerdict::Pass];
    assert!(successful_run(pass.into_iter(), pass.into_iter(), true));
    assert!(!successful_run(pass.into_iter(), pass.into_iter(), false));
    for failure in [
        CaseVerdict::Fail,
        CaseVerdict::Missing,
        CaseVerdict::WorkerExit,
        CaseVerdict::ZeroLaunch,
    ] {
        assert!(!successful_run(
            [failure].into_iter(),
            pass.into_iter(),
            true
        ));
        assert!(!successful_run(
            pass.into_iter(),
            [failure].into_iter(),
            true
        ));
    }
}

#[test]
fn receipt_output_propagates_write_and_flush_errors() {
    struct Broken(bool);
    impl Write for Broken {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if self.0 {
                Ok(bytes.len())
            } else {
                Err(io::ErrorKind::BrokenPipe.into())
            }
        }
        fn flush(&mut self) -> io::Result<()> {
            Err(io::ErrorKind::BrokenPipe.into())
        }
    }
    for fail_flush in [false, true] {
        let output = ReceiptOutput::new(Broken(fail_flush));
        output.emit(&serde_json::json!({"case": "fixture"}));
        assert_eq!(
            output.finish().unwrap_err().kind(),
            io::ErrorKind::BrokenPipe
        );
    }
}
