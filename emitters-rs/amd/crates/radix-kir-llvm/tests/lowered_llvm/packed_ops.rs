//! Packed-ops and integer dot4 LLVM IR assertions migrated from
//! `crates/radix-kir-lower/tests/packed_ops.rs`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "bit-exact packed integer dot lane arithmetic in tests"
)]

use std::collections::HashMap;

use crate::{llvm_targets, print_llvm};
use radix_kir::build::expr::{
    add, float_from_bits, group_x, int_dot, int_dot_lanes, lit_int, lit_u32, mul, thread_x,
};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::ir::FloatBits;
use radix_kir::printer::Printer;
use radix_kir::types::{AccessWidth, ElemType, Packed};
use radix_kir::{Access, KernelTier, Launch, Program, ScalarType, Size, Target, validate};
use radix_kir_llvm::LlvmPrinter;

const LANES: u32 = 65536;

pub fn packed_ops_program(target: &Target) -> Program {
    let mut k = KernelBuilder::new("ops");
    let a = k.buffer("a", ScalarType::U32, Access::Read);
    let b = k.buffer("b", ScalarType::U32, Access::Read);
    let acc = k.buffer("acc", ScalarType::I32, Access::Read);
    let bytes = k.buffer(
        "bytes",
        ElemType::Packed(Packed { bits: 8, block: 1 }),
        Access::Read,
    );
    let outputs: Vec<_> = [
        ("dot_ss", ScalarType::I32),
        ("dot_su", ScalarType::I32),
        ("dot_us", ScalarType::I32),
        ("dot_uu", ScalarType::I32),
        ("load1", ScalarType::U32),
        ("load2", ScalarType::U32),
        ("load4", ScalarType::U32),
        ("half", ScalarType::F32),
        ("brain", ScalarType::F32),
    ]
    .into_iter()
    .map(|(name, ty)| (name, k.buffer(name, ty, Access::Write)))
    .collect();
    let t = k.bind(add(mul(group_x(), lit_u32(64)), thread_x()));
    let (word_a, word_b, c) = (a.load(t.clone()), b.load(t.clone()), acc.load(t.clone()));
    let values = [
        int_dot(word_a.clone(), word_b.clone(), c.clone(), true, true),
        int_dot(word_a.clone(), word_b.clone(), c.clone(), true, false),
        int_dot(word_a.clone(), word_b.clone(), c.clone(), false, true),
        int_dot(word_a.clone(), word_b, c, false, false),
        bytes.packed_load(t.clone(), AccessWidth::W1),
        bytes.packed_load(t.clone(), AccessWidth::W2),
        bytes.packed_load(t.clone(), AccessWidth::W4),
        float_from_bits(word_a.clone(), FloatBits::Half),
        float_from_bits(word_a, FloatBits::Brain),
    ];
    for ((_, out), value) in outputs.iter().zip(values) {
        k.store(out.at(t.clone()), value);
    }
    let mut program = ProgramBuilder::new("ops", target, KernelTier::Default);
    program.stage(
        k.finish(),
        Launch::linear(Size::lit(64), Size::lit(u64::from(LANES / 64))),
    );
    program.build()
}

#[test]
fn packed_ops_print_on_nvptx_and_amdgcn_llvm() {
    for (printer, target, _) in llvm_targets() {
        let p = packed_ops_program(&target);
        let printed = print_llvm(&printer, &p, &target);
        assert!(printed.artifact.text().unwrap().contains("define "));
    }
}

#[test]
fn integer_dot_lanes_emit_nvvm_idp4a_and_amd_dot4_helpers() {
    let build = |target: &Target| {
        let mut k = KernelBuilder::new("lane_dot");
        let signed = k.buffer("signed", ScalarType::I32, Access::Read);
        let unsigned = k.buffer("unsigned", ScalarType::U32, Access::Read);
        let signed_b = k.buffer("signed_b", ScalarType::I32, Access::Read);
        let unsigned_b = k.buffer("unsigned_b", ScalarType::U32, Access::Read);
        let output = k.buffer("output", ScalarType::I32, Access::Write);
        let a_s: [_; 4] = std::array::from_fn(|i| signed.load(lit_int(ScalarType::I64, i as i128)));
        let a_u: [_; 4] =
            std::array::from_fn(|i| unsigned.load(lit_int(ScalarType::I64, i as i128)));
        let b_s: [_; 4] =
            std::array::from_fn(|i| signed_b.load(lit_int(ScalarType::I64, i as i128)));
        let b_u: [_; 4] =
            std::array::from_fn(|i| unsigned_b.load(lit_int(ScalarType::I64, i as i128)));
        for (slot, (a, b, a_signed, b_signed)) in [
            (a_s.clone(), b_s.clone(), true, true),
            (a_s, b_u.clone(), true, false),
            (a_u.clone(), b_s, false, true),
            (a_u, b_u, false, false),
        ]
        .into_iter()
        .enumerate()
        {
            k.store(
                output.at(lit_int(ScalarType::I64, slot as i128)),
                int_dot_lanes(a, b, a_signed, b_signed),
            );
        }
        let mut p = ProgramBuilder::new("lane_dot", target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        p.build()
    };

    let nvptx_target = Target::nvptx_sm80();
    let nvptx_program = build(&nvptx_target);
    let nvptx = print_llvm(&LlvmPrinter::nvptx(), &nvptx_program, &nvptx_target)
        .artifact
        .text()
        .unwrap()
        .to_owned();
    for form in ["s.s", "s.u", "u.s", "u.u"] {
        assert!(
            nvptx.contains(&format!("@llvm.nvvm.idp4a.{form}")),
            "{form}"
        );
    }

    let amd_target = Target::amdgcn_gfx942();
    let amd_program = build(&amd_target);
    let amd = print_llvm(&LlvmPrinter::amdgcn_gfx942(), &amd_program, &amd_target)
        .artifact
        .text()
        .unwrap()
        .to_owned();
    for form in ["ss", "su", "us", "uu"] {
        assert!(amd.contains(&format!("@kir.dot4.{form}")), "{form}");
    }
}

#[test]
fn the_native_dot_is_used_where_it_takes_the_signedness() {
    let text = |printer: &LlvmPrinter, target: &Target| {
        let p = packed_ops_program(target);
        validate(&p, target).unwrap();
        printer
            .print(&p, target)
            .unwrap()
            .artifact
            .text()
            .unwrap()
            .to_owned()
    };
    let nvptx = text(&LlvmPrinter::nvptx(), &Target::nvptx_sm80());
    for (form, intrinsic) in [("ss", "s.s"), ("su", "s.u"), ("us", "u.s"), ("uu", "u.u")] {
        let helper = nvptx
            .split(&format!("define internal i32 @kir.dot4.{form}"))
            .nth(1)
            .unwrap()
            .split('}')
            .next()
            .unwrap();
        assert!(
            helper.contains(&format!(
                "%r = call i32 @llvm.nvvm.idp4a.{intrinsic}(i32 %a, i32 %b, i32 %c)"
            )),
            "wrong operands or accumulator in {form}: {helper}"
        );
        assert!(helper.contains("ret i32 %r"), "{form}: {helper}");
    }
    let amd = text(&LlvmPrinter::amdgcn_gfx942(), &Target::amdgcn_gfx942());
    for (form, intrinsic) in [("ss", "sdot4"), ("uu", "udot4")] {
        let helper = amd
            .split(&format!("define internal i32 @kir.dot4.{form}"))
            .nth(1)
            .unwrap()
            .split('}')
            .next()
            .unwrap();
        assert!(
            helper.contains(&format!(
                "%r = call i32 @llvm.amdgcn.{intrinsic}(i32 %a, i32 %b, i32 %c, i1 false)"
            )),
            "wrong operands, accumulator or saturation in {form}: {helper}"
        );
        assert!(helper.contains("ret i32 %r"), "{form}: {helper}");
    }
    // Mixed signedness biases the unsigned operand and corrects with a second signed dot.
    for (form, signed, unsigned) in [("su", "%a", "%b"), ("us", "%b", "%a")] {
        let mixed = amd
            .split(&format!("define internal i32 @kir.dot4.{form}"))
            .nth(1)
            .unwrap()
            .split('}')
            .next()
            .unwrap();
        assert!(mixed.contains(&format!("xor i32 {unsigned}, -2139062144")));
        assert!(mixed.contains(&format!("@llvm.amdgcn.sdot4(i32 {signed}, i32 %biased")));
        assert!(mixed.contains(&format!("@llvm.amdgcn.sdot4(i32 {signed}, i32 16843009")));
        assert!(mixed.contains("shl i32 %sum, 7"));
    }
}

fn evaluate_emitted_amd_dot(function: &str, a: u32, b: u32, c: i32) -> i32 {
    fn typed_i32(arg: &str) -> &str {
        arg.strip_prefix("i32 ").expect("i32 sdot4 operand")
    }

    fn operand(text: &str, values: &HashMap<String, u32>) -> u32 {
        let text = text.trim();
        if let Some(name) = text.strip_prefix('%') {
            *values
                .get(name)
                .unwrap_or_else(|| panic!("undefined LLVM value %{name}"))
        } else {
            text.parse::<i32>()
                .unwrap_or_else(|_| panic!("unexpected i32 operand {text}")) as u32
        }
    }

    let mut values = HashMap::from([
        ("a".to_owned(), a),
        ("b".to_owned(), b),
        ("c".to_owned(), c as u32),
    ]);
    let mut returned = None;
    for line in function.lines().map(str::trim) {
        if let Some(value) = line.strip_prefix("ret i32 %") {
            returned = Some(value.trim().to_owned());
            continue;
        }
        let Some((name, rhs)) = line.strip_prefix('%').and_then(|s| s.split_once(" = ")) else {
            continue;
        };
        let value = if let Some(args) = rhs.strip_prefix("xor i32 ") {
            let (left, right) = args.split_once(',').expect("xor operands");
            operand(left, &values) ^ operand(right, &values)
        } else if let Some(args) = rhs
            .strip_prefix("call i32 @llvm.amdgcn.sdot4(")
            .and_then(|s| s.strip_suffix(')'))
        {
            let args: Vec<_> = args.split(',').map(str::trim).collect();
            assert_eq!(args.len(), 4, "unexpected sdot4 call: {line}");
            assert_eq!(args[3], "i1 false", "sdot4 must not saturate: {line}");
            let (left, right, acc) = (
                operand(typed_i32(args[0]), &values),
                operand(typed_i32(args[1]), &values),
                operand(typed_i32(args[2]), &values),
            );
            let mut sum = acc;
            for lane in 0..4 {
                let shift = lane * 8;
                let x = i32::from((left >> shift) as u8 as i8);
                let y = i32::from((right >> shift) as u8 as i8);
                sum = sum.wrapping_add(x.wrapping_mul(y) as u32);
            }
            sum
        } else if let Some(args) = rhs.strip_prefix("shl i32 ") {
            let (input, shift) = args.split_once(',').expect("shift operands");
            operand(input, &values).wrapping_shl(operand(shift, &values))
        } else if let Some(args) = rhs.strip_prefix("sub i32 ") {
            let (left, right) = args.split_once(',').expect("sub operands");
            operand(left, &values).wrapping_sub(operand(right, &values))
        } else if let Some(args) = rhs.strip_prefix("add i32 ") {
            let (left, right) = args.split_once(',').expect("add operands");
            operand(left, &values).wrapping_add(operand(right, &values))
        } else {
            panic!("unexpected emitted mixed-dot instruction: {line}");
        };
        assert!(
            values.insert(name.to_owned(), value).is_none(),
            "duplicate LLVM value %{name}"
        );
    }
    returned
        .and_then(|name| values.get(&name).copied())
        .expect("mixed-dot helper returns a defined i32") as i32
}

fn mixed_dot_lane_oracle(a: u32, b: u32, acc: i32, a_signed: bool, b_signed: bool) -> i32 {
    let mut sum = i64::from(acc);
    for lane in 0..4 {
        let x = (a >> (lane * 8)) as u8;
        let y = (b >> (lane * 8)) as u8;
        let x = if a_signed {
            i64::from(x as i8)
        } else {
            i64::from(x)
        };
        let y = if b_signed {
            i64::from(y as i8)
        } else {
            i64::from(y)
        };
        sum += x * y;
    }
    sum as i32
}

#[test]
fn emitted_mixed_amd_dot_dataflow_matches_lane_oracle() {
    let target = Target::amdgcn_gfx942();
    let amd = print_llvm(
        &LlvmPrinter::amdgcn_gfx942(),
        &packed_ops_program(&target),
        &target,
    )
    .artifact
    .text()
    .unwrap()
    .to_owned();
    let signed_words = [0x807f_ff01u32, 0x8080_8080, 0x7f7f_7f7f, 0];
    let unsigned_words = [0xff00_807fu32, 0xffff_ffff, 0, 0x8080_8080, 0x0101_0101];
    let accumulators = [i32::MIN, -1, 0, i32::MAX];

    for (form, a_signed, b_signed) in [("su", true, false), ("us", false, true)] {
        let marker = format!("define internal i32 @kir.dot4.{form}");
        let function = amd
            .split_once(&marker)
            .unwrap_or_else(|| panic!("missing emitted helper {marker}"))
            .1
            .split_once('}')
            .expect("mixed-dot helper ends")
            .0;
        let (sample_a, sample_b) = if a_signed {
            (0x0101_0101, 0x0202_0202)
        } else {
            (0x0202_0202, 0x0101_0101)
        };
        let sample_acc = 1234;
        let expected = mixed_dot_lane_oracle(sample_a, sample_b, sample_acc, a_signed, b_signed);
        let flags: Vec<_> = function.match_indices("i1 false").map(|(i, _)| i).collect();
        assert_eq!(flags.len(), 2, "{form} must have two non-saturating dots");
        for position in flags {
            let mut changed = function.to_owned();
            changed.replace_range(position..position + "i1 false".len(), "i1 true");
            assert!(
                std::panic::catch_unwind(|| {
                    evaluate_emitted_amd_dot(&changed, sample_a, sample_b, sample_acc)
                })
                .is_err(),
                "{form} accepted a saturating dot"
            );
        }
        for (mutation, changed) in [
            (
                "omitted correction",
                function.replace("  %r = add i32 %dot, %correction", "  %r = add i32 %dot, 0"),
            ),
            (
                "reversed correction",
                function.replace(
                    "  %r = add i32 %dot, %correction",
                    "  %r = sub i32 %dot, %correction",
                ),
            ),
            (
                "dropped accumulator",
                function.replace("i32 %biased, i32 %c,", "i32 %biased, i32 0,"),
            ),
        ] {
            assert_ne!(
                evaluate_emitted_amd_dot(&changed, sample_a, sample_b, sample_acc),
                expected,
                "{form} accepted {mutation}"
            );
        }
        for &signed in &signed_words {
            for &unsigned in &unsigned_words {
                let (a, b) = if a_signed {
                    (signed, unsigned)
                } else {
                    (unsigned, signed)
                };
                for &acc in &accumulators {
                    assert_eq!(
                        evaluate_emitted_amd_dot(function, a, b, acc),
                        mixed_dot_lane_oracle(a, b, acc, a_signed, b_signed),
                        "{form}: a={a:#010x}, b={b:#010x}, acc={acc}"
                    );
                }
            }
        }
    }
}
