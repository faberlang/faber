#[derive(Clone, Copy)]
pub enum ErrCode {
    Neg,
    Zero,
    Big,
}

#[derive(Clone, Copy)]
pub enum OuterErr {
    Wrap,
}

impl From<ErrCode> for OuterErr {
    fn from(_: ErrCode) -> Self {
        OuterErr::Wrap
    }
}

pub fn nested_break_continue_outer(limit: i32, stop: i32) -> i32 {
    let mut i: i32 = 0;
    let mut acc: i32 = 0;
    'outer: loop {
        if i >= limit {
            break 'outer;
        }
        let mut j: i32 = 0;
        loop {
            if j >= limit {
                break;
            }
            if i == stop && j == 1 {
                acc = acc.wrapping_add(100);
                break 'outer;
            }
            if j == 2 {
                i = i.wrapping_add(1);
                continue 'outer;
            }
            acc = acc.wrapping_add(i.wrapping_mul(10).wrapping_add(j));
            j = j.wrapping_add(1);
        }
        i = i.wrapping_add(1);
    }
    acc
}

pub fn three_level_break(n: i32, target: i32) -> i32 {
    let mut r: i32 = 0;
    let mut out: i32 = -1;
    'l0: loop {
        if r >= n {
            break 'l0;
        }
        let mut c: i32 = 0;
        'l1: loop {
            if c >= n {
                break 'l1;
            }
            let mut d: i32 = 0;
            loop {
                if d >= n {
                    break;
                }
                let code = r.wrapping_mul(100).wrapping_add(c.wrapping_mul(10)).wrapping_add(d);
                if code == target {
                    out = code;
                    break 'l0;
                }
                if d == 1 {
                    break 'l1;
                }
                d = d.wrapping_add(1);
            }
            c = c.wrapping_add(1);
        }
        r = r.wrapping_add(1);
    }
    out
}

pub fn classify_i32(x: i32) -> i32 {
    match x {
        -2 | -1 => 10,
        0 | 1 | 2 => 20,
        10 | 20 => 30,
        30..=35 => 40,
        _ => -1,
    }
}

pub fn classify_u32(op: u32) -> u32 {
    match op {
        0 | 1 => 100,
        2 | 4 | 8 => 200,
        16..=19 => 300,
        _ => 999,
    }
}

pub fn classify_u8(b: u8) -> u8 {
    match b {
        0 | 9 | 10 | 13 | 32 => 1,
        48..=57 => 2,
        65 | 97 => 3,
        _ => 0,
    }
}

pub fn classify_char(c: char) -> i32 {
    match c {
        'a' | 'e' | 'i' | 'o' | 'u' => 1,
        '0'..='9' => 2,
        '\n' | '\t' | ' ' => 3,
        _ => -1,
    }
}

pub fn res_step1(x: i64) -> Result<i64, ErrCode> {
    if x < 0 {
        Err(ErrCode::Neg)
    } else if x == 0 {
        Err(ErrCode::Zero)
    } else {
        Ok(x.wrapping_mul(2))
    }
}

pub fn res_step2(a: i64) -> Result<i64, ErrCode> {
    if a > 100 {
        Err(ErrCode::Big)
    } else {
        Ok(a.wrapping_add(7))
    }
}

pub fn res_chain(x: i64) -> Result<i64, ErrCode> {
    let a = res_step1(x)?;
    let b = res_step2(a)?;
    Ok(a.wrapping_add(b))
}

pub fn opt_step1(x: i64) -> Option<i64> {
    if x < 0 {
        None
    } else {
        Some(x.wrapping_add(3))
    }
}

pub fn opt_step2(u: i64) -> Option<i64> {
    if u > 50 {
        None
    } else {
        Some(u.wrapping_mul(4))
    }
}

pub fn opt_chain(x: i64) -> Option<i64> {
    let u = opt_step1(x)?;
    let v = opt_step2(u)?;
    Some(u.wrapping_mul(v))
}

pub fn res_convert_unsupported(x: i64) -> Result<i64, OuterErr> {
    let a = res_step1(x)?;
    Ok(a)
}
