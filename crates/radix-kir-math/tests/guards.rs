//! A value defined inside a guarded block holds nothing on a lane that skips
//! the block, so it is read after the block only through a select on the
//! guard's own condition.

use radix_kir_math::Function;
use radix_kir_math::ir::{Op, Prog, V};

/// The operands an operation reads.
fn reads(op: Op) -> Vec<V> {
    match op {
        Op::Input(_) | Op::ConstFloat(_) | Op::ConstInt(_) => vec![],
        Op::Neg(a)
        | Op::Abs(a)
        | Op::Sqrt(a)
        | Op::RoundEven(a)
        | Op::Not(a)
        | Op::Convert(a, _)
        | Op::Bitcast(a, _) => vec![a],
        Op::Add(a, b)
        | Op::Sub(a, b)
        | Op::Mul(a, b)
        | Op::Div(a, b)
        | Op::MulLo(a, b)
        | Op::MulHi(a, b)
        | Op::And(a, b)
        | Op::Or(a, b)
        | Op::Xor(a, b)
        | Op::Shl(a, b)
        | Op::Shr(a, b)
        | Op::Cmp(_, a, b) => vec![a, b],
        Op::Fma(a, b, c) | Op::Select(a, b, c) => vec![a, b, c],
        Op::Guard(cond, _) => vec![cond],
    }
}

/// The reads of a guarded value outside its block that are not a select arm on
/// the block's condition.
fn unguarded_reads(prog: &Prog) -> Vec<String> {
    // For each operation, the innermost guard around it: (condition, last
    // operation of its block).
    let mut owner: Vec<Option<(V, usize)>> = vec![None; prog.ops.len()];
    for (at, op) in prog.ops.iter().enumerate() {
        if let Op::Guard(cond, len) = *op {
            let end = at + len as usize;
            for slot in &mut owner[at + 1..=end] {
                *slot = Some((cond, end));
            }
        }
    }
    let mut bad = Vec::new();
    for (at, op) in prog.ops.iter().enumerate() {
        for (position, operand) in reads(*op).into_iter().enumerate() {
            let Some((cond, end)) = owner[operand.0 as usize] else {
                continue;
            };
            let inside = owner[at].is_some_and(|(_, inner_end)| inner_end <= end) && at <= end;
            let arm = matches!(op, Op::Select(c, ..) if *c == cond) && position > 0;
            if !(inside || arm) {
                bad.push(format!("op {at} reads guarded value {}", operand.0));
            }
        }
    }
    for output in &prog.outputs {
        if owner[output.0 as usize].is_some() {
            bad.push(format!("output {} is a guarded value", output.0));
        }
    }
    bad
}

#[test]
fn a_guarded_value_is_read_only_through_a_select_on_its_condition() {
    for function in Function::ALL {
        let bad = unguarded_reads(&function.expand_f32());
        assert!(bad.is_empty(), "f32 {}: {bad:?}", function.name());
        if let Some(prog) = function.expand_f64() {
            let bad = unguarded_reads(&prog);
            assert!(bad.is_empty(), "f64 {}: {bad:?}", function.name());
        }
    }
}
