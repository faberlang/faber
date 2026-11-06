use handroll::Magnus;

fn emit(op: &str, a: &Magnus, b: &Magnus, cap: u64, expected: String) {
    println!("{op}|{a}|{b}|{cap}|{expected}");
}

fn main() {
    let mut values = vec![
        "0".to_owned(),
        "1".to_owned(),
        "-1".to_owned(),
        "4294967295".into(),
        "4294967296".into(),
        "18446744073709551616".into(),
        "-18446744073709551616".into(),
    ];
    let mut seed = 0x6a09e667f3bcc909u64;
    for limbs in 1..=12 {
        for _ in 0..8 {
            let mut hex = String::new();
            for _ in 0..limbs {
                seed = seed.wrapping_add(0x9e3779b97f4a7c15);
                let mut z = seed;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                hex.push_str(&format!("{:08x}", z as u32));
            }
            let n = match Magnus::parse_radix(&hex, handroll::Radix::Hex) {
                Ok(value) => value,
                Err(error) => {
                    eprintln!("generated hexadecimal was invalid: {error}");
                    std::process::exit(2);
                }
            };
            values.push(if seed & 1 == 0 {
                n.to_string()
            } else {
                format!("-{n}")
            });
        }
    }
    let nums: Vec<_> = values
        .iter()
        .map(|s| match Magnus::parse_decimal(s) {
            Ok(value) => value,
            Err(error) => {
                eprintln!("generated decimal was invalid: {error}");
                std::process::exit(2);
            }
        })
        .collect();
    for a in &nums {
        for b in &nums {
            let ordering = match a.cmp(b) {
                std::cmp::Ordering::Less => -1,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            };
            emit("cmp", a, b, 0, ordering.to_string());
            emit("add", a, b, 0, (a.clone() + b.clone()).to_string());
            emit("sub", a, b, 0, (a.clone() - b.clone()).to_string());
            emit("mul", a, b, 0, (a.clone() * b.clone()).to_string());
            let product = a.clone() * b.clone();
            let bits = product.bit_len();
            for cap in [bits.saturating_sub(1), bits, bits.saturating_add(1)] {
                let expected = a
                    .mul_within(b, cap)
                    .map_or_else(|e| format!("ERR:{e:?}"), |x| x.to_string());
                emit("mulwithin", a, b, cap, expected);
            }
        }
    }
}
