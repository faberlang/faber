//! Compare width-bounded floor division with the inline-result compatibility API.
//! Run with `cargo run --release --locked -p handroll --example floor_division_cost`.

use handroll::wide_limbs::{limbs_div_floor, limbs_rem_floor, with_floor_division};
use std::hint::black_box;
use std::time::Instant;

fn main() {
    for bits in [256_u16, 512] {
        for denominator in [[13_u64, 0], [13, 1]] {
            for remainder in [false, true] {
                for inline_result in [false, true] {
                    let mut numerator = [0xdead_beef_cafe_babe_u64; 8];
                    numerator[usize::from(bits) / 64 - 1] = 0x1234_5678_9abc_def0;
                    let mut samples = Vec::new();
                    let mut checksum = 0_u64;
                    for _ in 0..6 {
                        let start = Instant::now();
                        for _ in 0..20_000 {
                            let word = if inline_result {
                                let value = if remainder {
                                    limbs_rem_floor(
                                        black_box(&numerator),
                                        bits,
                                        false,
                                        black_box(&denominator),
                                        128,
                                        false,
                                        bits,
                                    )
                                } else {
                                    limbs_div_floor(
                                        black_box(&numerator),
                                        bits,
                                        false,
                                        black_box(&denominator),
                                        128,
                                        false,
                                        bits,
                                    )
                                }
                                .unwrap();
                                black_box(&value[..]);
                                value[0]
                            } else {
                                with_floor_division(
                                    black_box(&numerator),
                                    bits,
                                    false,
                                    black_box(&denominator),
                                    128,
                                    false,
                                    bits,
                                    remainder,
                                    |words, negative| {
                                        black_box((words, negative));
                                        words[0]
                                    },
                                )
                                .unwrap()
                            };
                            checksum = checksum.wrapping_add(word);
                        }
                        samples.push(start.elapsed().as_secs_f64() * 1000.0);
                    }
                    samples.remove(0);
                    samples.sort_by(f64::total_cmp);
                    println!(
                        "bits={bits} divisor_high={} remainder={remainder} inline_result={inline_result} median_ms={:.3} checksum={checksum}",
                        denominator[1], samples[2]
                    );
                }
            }
        }
    }
}
