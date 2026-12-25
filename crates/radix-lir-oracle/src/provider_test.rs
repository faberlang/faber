use super::*;

const SAMPLE_LIR: &str = r#"(lir (schema 1) (name "provider_test_mod")
  (entries
    (entry export "i64_add" fn0)
    (entry export "sdiv64" fn1)
    (entry export "sext_i8_i64" fn2)
    (entry export "sub_i8" fn3)
    (entry export "sub_i16" fn4)
    (entry export "fadd" fn5)
    (entry export "noop" fn6)
    (entry main "main_only" fn6))
  (functions
    (fn fn0 "i64_add" (sig (cc fast) (params i64 i64) (rets i64))
      (block bb0 (params (v0 i64) (v1 i64))
        (inst (res (v2 i64)) (int add v0 v1))
        (ret v2)))
    (fn fn1 "sdiv64" (sig (cc fast) (params i64 i64) (rets i64))
      (block bb0 (params (v0 i64) (v1 i64))
        (inst (res (v2 i64)) (int sdiv.floor v0 v1))
        (ret v2)))
    (fn fn2 "sext_i8_i64" (sig (cc fast) (params i8) (rets i64))
      (block bb0 (params (v0 i8))
        (inst (res (v1 i64)) (convert sext v0 i64))
        (ret v1)))
    (fn fn3 "sub_i8" (sig (cc fast) (params i8 i8) (rets i8))
      (block bb0 (params (v0 i8) (v1 i8))
        (inst (res (v2 i8)) (int sub v0 v1))
        (ret v2)))
    (fn fn4 "sub_i16" (sig (cc fast) (params i16 i16) (rets i16))
      (block bb0 (params (v0 i16) (v1 i16))
        (inst (res (v2 i16)) (int sub v0 v1))
        (ret v2)))
    (fn fn5 "fadd" (sig (cc fast) (params f64 f64) (rets f64))
      (block bb0 (params (v0 f64) (v1 f64))
        (inst (res (v2 f64)) (float fadd v0 v1))
        (ret v2)))
    (fn fn6 "noop" (sig (cc fast) (params) (rets))
      (block bb0
        (ret)))))"#;

fn args(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_owned()).collect()
}

fn assert_exit(out: &CliOutput, code: u8, stdout: &str) {
    assert_eq!(out.exit_code, code, "unexpected output: {out:?}");
    assert_eq!(out.stdout, stdout, "unexpected output: {out:?}");
    assert_eq!(out.stderr, "", "unexpected output: {out:?}");
}

#[test]
fn provider_version_output_and_parse() {
    let action = parse_args(&args(&["--version"])).expect("parse --version");
    assert_eq!(action, CliAction::Version);
    let out = version_output();
    assert_exit(&out, 0, "radix-lir-oracle 1\n");
    assert!(parse_args(&args(&["--version", "extra"])).is_err());
    assert!(parse_args(&args(&[])).is_err());
    assert!(parse_args(&args(&["only_path.lir"])).is_err());
}

#[test]
fn provider_i64_add_and_wrapping_max_plus_one() {
    let out = execute_text(SAMPLE_LIR, "i64_add", &args(&["-1", "1"]));
    assert_exit(&out, 0, "returned 0\n");

    let wrap = execute_text(SAMPLE_LIR, "i64_add", &args(&["9223372036854775807", "1"]));
    assert_exit(&wrap, 0, "returned -9223372036854775808\n");
}

#[test]
fn provider_floored_sdiv64() {
    let out = execute_text(SAMPLE_LIR, "sdiv64", &args(&["-7", "2"]));
    assert_exit(&out, 0, "returned -4\n");
}

#[test]
fn provider_narrow_arg_wrap() {
    let out = execute_text(SAMPLE_LIR, "sext_i8_i64", &args(&["255"]));
    assert_exit(&out, 0, "returned -1\n");

    let out_200 = execute_text(SAMPLE_LIR, "sext_i8_i64", &args(&["200"]));
    assert_exit(&out_200, 0, "returned -56\n");
}

#[test]
fn provider_narrow_ret_canonicalization() {
    let out8 = execute_text(SAMPLE_LIR, "sub_i8", &args(&["0", "1"]));
    assert_exit(&out8, 0, "returned 255\n");

    let out16 = execute_text(SAMPLE_LIR, "sub_i16", &args(&["0", "1"]));
    assert_exit(&out16, 0, "returned 65535\n");
}

#[test]
fn provider_zero_returns_prints_bare_returned() {
    let out = execute_text(SAMPLE_LIR, "noop", &args(&[]));
    assert_exit(&out, 0, "returned\n");
}

#[test]
fn provider_div_by_zero_traps_with_exit_3() {
    let out = execute_text(SAMPLE_LIR, "sdiv64", &args(&["10", "0"]));
    assert_exit(&out, 3, "trap div-by-zero\n");
}

#[test]
fn provider_error_cases_exit_2_with_empty_stdout() {
    let unknown = execute_text(SAMPLE_LIR, "missing", &args(&[]));
    assert_eq!(unknown.exit_code, 2, "{unknown:?}");
    assert_eq!(unknown.stdout, "", "{unknown:?}");
    assert!(unknown.stderr.starts_with("error: "), "{unknown:?}");
    assert!(unknown.stderr.contains("unknown export"), "{unknown:?}");

    let non_export = execute_text(SAMPLE_LIR, "main_only", &args(&[]));
    assert_eq!(non_export.exit_code, 2, "{non_export:?}");
    assert_eq!(non_export.stdout, "", "{non_export:?}");
    assert!(non_export.stderr.starts_with("error: "), "{non_export:?}");

    let arity = execute_text(SAMPLE_LIR, "i64_add", &args(&["1"]));
    assert_eq!(arity.exit_code, 2, "{arity:?}");
    assert_eq!(arity.stdout, "", "{arity:?}");
    assert!(arity.stderr.contains("arity mismatch"), "{arity:?}");

    let malformed = execute_text(SAMPLE_LIR, "i64_add", &args(&["0x1", "2"]));
    assert_eq!(malformed.exit_code, 2, "{malformed:?}");
    assert_eq!(malformed.stdout, "", "{malformed:?}");
    assert!(
        malformed.stderr.contains("malformed integer argument"),
        "{malformed:?}"
    );

    let overflow = execute_text(
        SAMPLE_LIR,
        "i64_add",
        &args(&["999999999999999999999999999999999999999999", "0"]),
    );
    assert_eq!(overflow.exit_code, 2, "{overflow:?}");
    assert_eq!(overflow.stdout, "", "{overflow:?}");
    assert!(
        overflow.stderr.contains("malformed integer argument"),
        "{overflow:?}"
    );

    let float_sig = execute_text(SAMPLE_LIR, "fadd", &args(&["1.0", "2.0"]));
    assert_eq!(float_sig.exit_code, 2, "{float_sig:?}");
    assert_eq!(float_sig.stdout, "", "{float_sig:?}");
    assert!(
        float_sig.stderr.contains("unsupported type"),
        "{float_sig:?}"
    );

    let garbage = execute_text("not a valid lir document", "i64_add", &args(&["1", "2"]));
    assert_eq!(garbage.exit_code, 2, "{garbage:?}");
    assert_eq!(garbage.stdout, "", "{garbage:?}");
    assert!(garbage.stderr.starts_with("error: "), "{garbage:?}");
}
