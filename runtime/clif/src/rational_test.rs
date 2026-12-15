use super::*;
use crate::inf::{__faber_clif_v1_inf_int as int, __faber_clif_v1_inf_release as release_inf};
use crate::magnus::Magnus;

#[test]
fn rational_abi_aliases_large_components_and_reclamation() {
    let arena = Arena::new();
    let ptr = std::ptr::from_ref(&arena);
    let huge =
        Magnus::parse_decimal("123456789012345678901234567890123456789012345678901").unwrap();
    let n = crate::inf::make_pooled(ptr, huge.clone());
    let d = int(ptr, -1);
    let r = unsafe { __faber_clif_v1_rational_new(ptr, n, d) };
    unsafe {
        release_inf(ptr, n);
        release_inf(ptr, d);
        __faber_clif_v1_rational_retain(ptr, r);
        __faber_clif_v1_rational_release(ptr, r);
    }
    let projected = unsafe { __faber_clif_v1_rational_numerator(ptr, r) };
    let denominator = unsafe { __faber_clif_v1_rational_denominator(ptr, r) };
    unsafe { __faber_clif_v1_rational_release(ptr, r) };
    assert_eq!(unsafe { crate::inf::magnus(projected) }, &(-huge));
    assert_eq!(unsafe { crate::inf::magnus(denominator) }, &Magnus::one());
    unsafe {
        release_inf(ptr, projected);
        release_inf(ptr, denominator);
    }
    let a = int(ptr, 7);
    let b = int(ptr, 3);
    let kept = unsafe { __faber_clif_v1_rational_new(ptr, a, b) };
    unsafe {
        release_inf(ptr, a);
        release_inf(ptr, b);
    }
    let before = arena.allocations();
    for _ in 0..1000 {
        let n = int(ptr, 6);
        let d = int(ptr, 4);
        let value = unsafe { __faber_clif_v1_rational_new(ptr, n, d) };
        let n2 = unsafe { __faber_clif_v1_rational_numerator(ptr, value) };
        let d2 = unsafe { __faber_clif_v1_rational_denominator(ptr, value) };
        assert_eq!(unsafe { crate::inf::magnus(n2) }, &Magnus::from_i64(3));
        assert_eq!(unsafe { crate::inf::magnus(d2) }, &Magnus::from_i64(2));
        unsafe {
            release_inf(ptr, n);
            release_inf(ptr, d);
            release_inf(ptr, n2);
            release_inf(ptr, d2);
            __faber_clif_v1_rational_release(ptr, value);
        }
    }
    let kept_n = unsafe { __faber_clif_v1_rational_numerator(ptr, kept) };
    assert_eq!(unsafe { crate::inf::magnus(kept_n) }, &Magnus::from_i64(7));
    unsafe {
        release_inf(ptr, kept_n);
        __faber_clif_v1_rational_release(ptr, kept);
    }
    assert!(arena.allocations() <= before + 6);
    assert!(arena.rational_refs.borrow().is_empty());
    assert_eq!(arena.rational_free.borrow().len(), 2);
    assert!(arena.inf_refs.borrow().is_empty());
}

#[test]
fn rational_zero_denominator_child() {
    if std::env::var_os("RATIONAL_ZERO_CHILD").is_none() {
        return;
    }
    let arena = Arena::new();
    let ptr = std::ptr::from_ref(&arena);
    let n = int(ptr, 0);
    let d = int(ptr, 0);
    unsafe { __faber_clif_v1_rational_new(ptr, n, d) };
    panic!("zero denominator must trap");
}

#[test]
fn rational_zero_denominator_traps() {
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "rational::tests::rational_zero_denominator_child",
            "--nocapture",
        ])
        .env("RATIONAL_ZERO_CHILD", "1")
        .output()
        .unwrap();
    assert_eq!(
        output.status.code(),
        Some(radix_runtime_contract::trap::exit_status(
            TrapKind::ProgramLogic
        ))
    );
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains(&Trap::NumerusDivisionByZero.line()),
        "{stderr}"
    );
}
