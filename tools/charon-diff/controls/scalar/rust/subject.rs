// Reference scalar subject functions kept separate from the CLI driver.

pub fn scalar_add(a: i64, b: i64) -> i64 {
    a.checked_add(b).expect("scalar_add overflow")
}

pub fn scalar_sub(a: i64, b: i64) -> i64 {
    a.checked_sub(b).expect("scalar_sub overflow")
}

pub fn scalar_mul(a: i64, b: i64) -> i64 {
    a.checked_mul(b).expect("scalar_mul overflow")
}

// Floor division matching Faber's integer `/` semantics.
pub fn scalar_div(a: i64, b: i64) -> i64 {
    if b == 0 {
        panic!("scalar_div division by zero");
    }
    let q = a.checked_div(b).expect("scalar_div overflow");
    let r = a % b;
    if r != 0 && ((r < 0) != (b < 0)) {
        q - 1
    } else {
        q
    }
}
