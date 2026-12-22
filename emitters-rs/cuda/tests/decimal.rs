//! `d64` arithmetic: the `.func` library, its calls from a kernel, and the
//! library checked against `radix_kir::decimal`.
//!
//! `ptxas` and a GPU are not on every machine the tests run on, so the
//! numerical check is split: [`write_gpu_vectors`] writes the PTX, the inputs
//! and the expected results to the directory named by `KIR_DECIMAL_GPU_DIR`;
//! `tests/gpu/decimal_driver.c` runs them on a CUDA device and writes
//! `results.bin`; [`check_gpu_results`] compares that file with the oracle.

use crate::common::lint::lint;
use crate::common::ptx_sim::Module;
use faber_emit_cuda::PtxPrinter;
use radix_kir::build::expr::{decimal, lit_int, thread_x};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::decimal::{self as oracle, Decimal, DecimalRounding};
use radix_kir::ir::{CompareOp, DecimalOp};
use radix_kir::printer::Printer;
use radix_kir::{
    Access, Expr, FAULT_FATAL_ARITHMETIC, KernelTier, Launch, ScalarType, Size, Target,
};

fn lane() -> Expr {
    thread_x()
}

/// `out[i] = mantissa(store(op(widen(a[i]), widen(b[i]))))`, faulting on a bad
/// stored value, for every operation.
fn arithmetic() -> String {
    let target = Target::nvptx_sm80();
    let mut kernel = KernelBuilder::new("arith");
    let a = kernel.buffer("a", ScalarType::I64, Access::Read);
    let b = kernel.buffer("b", ScalarType::I64, Access::Read);
    let out = kernel.buffer("out", ScalarType::I64, Access::Write);
    let x = kernel.bind(decimal(DecimalOp::Widen, vec![a.load(lane())]));
    let y = kernel.bind(decimal(DecimalOp::Widen, vec![b.load(lane())]));
    let mut total = kernel.bind(decimal(
        DecimalOp::FromInt,
        vec![lit_int(ScalarType::I64, 3)],
    ));
    for op in [
        DecimalOp::Add,
        DecimalOp::Sub,
        DecimalOp::Mul,
        DecimalOp::Div,
    ] {
        let result = kernel.bind(decimal(op, vec![x.clone(), y.clone()]));
        total = kernel.bind(decimal(DecimalOp::Add, vec![total, result]));
    }
    let negated = kernel.bind(decimal(DecimalOp::Neg, vec![total]));
    let wide = kernel.bind(decimal(
        DecimalOp::ToInt {
            mode: DecimalRounding::HalfEven,
            to: ScalarType::I64,
        },
        vec![negated.clone()],
    ));
    let stored = kernel.bind(decimal(DecimalOp::Store, vec![negated.clone()]));
    let bad = decimal(DecimalOp::IsBad, vec![stored.clone()]);
    kernel.if_then(bad, |then| then.fault(FAULT_FATAL_ARITHMETIC, None));
    let ordered = decimal(DecimalOp::Compare(CompareOp::Lt), vec![x, y]);
    kernel.if_then(ordered, |then| {
        then.store(
            out.at(lane()),
            decimal(DecimalOp::Mantissa(ScalarType::I64), vec![wide]),
        );
    });
    kernel.store(
        out.at(lane()),
        decimal(DecimalOp::Mantissa(ScalarType::I64), vec![stored]),
    );
    let mut program = ProgramBuilder::new("arith", &target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let printed = PtxPrinter::nvptx()
        .print(&program.build(), &target)
        .expect("prints");
    printed.artifact.text().unwrap().to_owned()
}

#[test]
fn decimal_sqrt_kernel_calls_library_and_lints() {
    let target = Target::nvptx_sm80();
    let mut kernel = KernelBuilder::new("sqrt");
    let a = kernel.buffer("a", ScalarType::I64, Access::Read);
    let out = kernel.buffer("out", ScalarType::I64, Access::Write);
    let value = kernel.bind(decimal(DecimalOp::Widen, vec![a.load(lane())]));
    let root = kernel.bind(decimal(DecimalOp::Sqrt, vec![value]));
    let stored = kernel.bind(decimal(DecimalOp::Store, vec![root]));
    let bad = decimal(DecimalOp::IsBad, vec![stored.clone()]);
    kernel.if_then(bad, |then| then.fault(FAULT_FATAL_ARITHMETIC, None));
    kernel.store(
        out.at(lane()),
        decimal(DecimalOp::Mantissa(ScalarType::I64), vec![stored]),
    );
    let mut program = ProgramBuilder::new("sqrt", &target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let printed = PtxPrinter::nvptx()
        .print(&program.build(), &target)
        .expect("PTX decimal sqrt prints");
    let text = printed.artifact.text().unwrap();
    lint(text).unwrap_or_else(|error| panic!("{error}\n{text}"));
    assert!(text.contains("call.uni (kir_r), kir_dec_sqrt"), "{text}");
    assert!(text.contains("kir_dec_sqrt("), "{text}");
}

#[test]
fn a_decimal_kernel_calls_the_library_and_lints() {
    let text = arithmetic();
    lint(&text).unwrap_or_else(|error| panic!("{error}\n{text}"));
    for needle in [
        ".const .align 8 .u64 kir_dec_pow10[78]",
        ".func (",
        "call.uni (kir_r), kir_dec_add",
        "call.uni (kir_r), kir_dec_sub",
        "call.uni (kir_r), kir_dec_mul",
        "call.uni (kir_r), kir_dec_div",
        "call.uni (kir_r), kir_dec_cmp",
        "call.uni (kir_r), kir_dec_store",
        "call.uni (kir_r), kir_dec_to_int",
        "atom.acquire.gpu.global.cas.b64",
    ] {
        assert!(text.contains(needle), "{needle}\n{text}");
    }
}

/// The entry's signature survives the library ahead of it: the three buffers
/// and the fault record, each a 64-bit pointer.
#[test]
fn the_library_does_not_disturb_the_entry_signature() {
    let text = arithmetic();
    let signatures = crate::common::launch_args::ptx_entry_signatures(&text);
    assert_eq!(signatures["kir_arith"].param_sizes, vec![8; 4], "{text}");
}

#[test]
fn inline_decimal_operations_carry_no_library() {
    // Widen, FromInt (signed and unsigned), Neg, IsBad and Mantissa are all
    // emitted inline; exercise both integer extension cases as well.
    let target = Target::nvptx_sm80();
    let mut kernel = KernelBuilder::new("inline");
    let a = kernel.buffer("a", ScalarType::I64, Access::Read);
    let b = kernel.buffer("b", ScalarType::U64, Access::Read);
    let out_wide = kernel.buffer("out_wide", ScalarType::I64, Access::Write);
    let out_neg = kernel.buffer("out_neg", ScalarType::I64, Access::Write);
    let out_unsigned = kernel.buffer("out_unsigned", ScalarType::U64, Access::Write);
    let wide = kernel.bind(decimal(DecimalOp::Widen, vec![a.load(lane())]));
    let from_signed = kernel.bind(decimal(DecimalOp::FromInt, vec![a.load(lane())]));
    let from_unsigned = kernel.bind(decimal(DecimalOp::FromInt, vec![b.load(lane())]));
    let negated = kernel.bind(decimal(DecimalOp::Neg, vec![from_signed]));
    let bad_a = decimal(DecimalOp::IsBad, vec![negated.clone()]);
    let bad_b = decimal(DecimalOp::IsBad, vec![from_unsigned.clone()]);
    kernel.if_then(bad_a, |then| then.fault(FAULT_FATAL_ARITHMETIC, None));
    kernel.if_then(bad_b, |then| then.fault(FAULT_FATAL_ARITHMETIC, None));
    kernel.store(
        out_wide.at(lane()),
        decimal(DecimalOp::Mantissa(ScalarType::I64), vec![wide]),
    );
    kernel.store(
        out_neg.at(lane()),
        decimal(DecimalOp::Mantissa(ScalarType::I64), vec![negated]),
    );
    kernel.store(
        out_unsigned.at(lane()),
        decimal(DecimalOp::Mantissa(ScalarType::U64), vec![from_unsigned]),
    );
    let mut program = ProgramBuilder::new("inline", &target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let printed = PtxPrinter::nvptx()
        .print(&program.build(), &target)
        .unwrap_or_else(|e| panic!("{e}"));
    let text = printed.artifact.text().unwrap();
    lint(text).unwrap_or_else(|error| panic!("{error}\n{text}"));
    assert!(!text.contains("kir_dec_"), "{text}");
    assert!(!text.contains(".func"), "{text}");
    assert!(!text.contains("call.uni"), "{text}");
}

#[test]
fn a_kernel_without_decimals_carries_no_library() {
    let target = Target::nvptx_sm80();
    let mut kernel = KernelBuilder::new("plain");
    let y = kernel.buffer("y", ScalarType::U32, Access::Write);
    kernel.store(y.at(lane()), lane());
    let mut program = ProgramBuilder::new("plain", &target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let printed = PtxPrinter::nvptx()
        .print(&program.build(), &target)
        .unwrap();
    let text = printed.artifact.text().unwrap();
    assert!(!text.contains("kir_dec_"), "{text}");
}

// ---- the library against the oracle -----------------------------------------

/// The operations the GPU harness runs, each over records of two decimals.
const OPERATIONS: [&str; 13] = [
    "add",
    "sub",
    "mul",
    "div",
    "sqrt",
    "neg",
    "from_int",
    "cmp",
    "store",
    "trunc",
    "floor",
    "ceil",
    "half_even",
];

fn oracle_result(op: &str, a: Decimal, b: Decimal) -> [u8; 24] {
    match op {
        "add" => oracle::add(a, b).to_bytes(),
        "sub" => oracle::sub(a, b).to_bytes(),
        "mul" => oracle::mul(a, b).to_bytes(),
        "div" => oracle::div(a, b).to_bytes(),
        "sqrt" => oracle::sqrt(a).to_bytes(),
        "neg" => oracle::neg(a).to_bytes(),
        "from_int" => oracle::from_integer(a.value).to_bytes(),
        "cmp" => {
            let mut bytes = [0u8; 24];
            let order = oracle::compare(a, b) as i32;
            bytes[..4].copy_from_slice(&order.to_le_bytes());
            bytes
        }
        "store" => oracle::store(a).to_bytes(),
        "trunc" => oracle::to_integer(a, DecimalRounding::Trunc, false).to_bytes(),
        "floor" => oracle::to_integer(a, DecimalRounding::Floor, false).to_bytes(),
        "ceil" => oracle::to_integer(a, DecimalRounding::Ceil, false).to_bytes(),
        "half_even" => oracle::to_integer(a, DecimalRounding::HalfEven, false).to_bytes(),
        other => panic!("{other}"),
    }
}

/// A deterministic spread of decimals: small, scale-8 and wide values, powers
/// of ten, the carrier's edges and zero, at scales 0 to 40.
fn operands() -> Vec<Decimal> {
    let mut values: Vec<i128> = vec![
        0,
        1,
        -1,
        5,
        -5,
        10,
        -10,
        100_000_000,
        -100_000_000,
        150_000_000,
        250_000_000,
        -250_000_000,
        1_999_000_000,
        12_345_678_901_234,
        i128::from(i64::MAX),
        i128::from(i64::MIN),
        i128::from(u64::MAX),
        10i128.pow(18),
        10i128.pow(19),
        10i128.pow(30),
        -(10i128.pow(30)),
        10i128.pow(38),
        i128::MAX,
        i128::MIN,
        i128::MAX / 3,
        i128::MIN / 7,
        (1i128 << 100) + 12345,
        -((1i128 << 90) + 777),
        1i128 << 64,
        (1i128 << 64) - 1,
        1i128 << 63,
    ];
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for _ in 0..40 {
        let wide = (i128::from(next()) << 64) | i128::from(next());
        values.push(wide >> (next() % 120));
        values.push(i128::from(next() as i64) * 10i128.pow((next() % 20) as u32));
    }
    let scales = [0u32, 1, 2, 7, 8, 9, 10, 16, 20, 30, 37, 38, 40];
    let mut out = Vec::new();
    for (index, value) in values.iter().enumerate() {
        for step in 0..3 {
            let scale = scales[(index * 3 + step * 5 + index / 7) % scales.len()];
            out.push(Decimal {
                value: *value,
                scale,
                bad: false,
            });
        }
    }
    // A flagged operand, to see the flag carried.
    out.push(Decimal {
        value: 12,
        scale: 8,
        bad: true,
    });
    out
}

/// Records `(a, b)` for the harness: every operand against a rotating partner.
fn records() -> Vec<(Decimal, Decimal)> {
    let values = operands();
    let n = values.len();
    let mut out = Vec::new();
    for (index, a) in values.iter().enumerate() {
        for step in [0, 1, 5, 17, n / 2] {
            out.push((*a, values[(index + step) % n]));
        }
    }
    out
}

/// A test entry that runs `call` over the harness records.
fn harness_entry(op: &str) -> String {
    let (function, extra_decl, extra_arg, returns_word) = match op {
        "add" | "sub" | "mul" | "div" => (format!("kir_dec_{op}"), "", "", false),
        "sqrt" | "neg" | "from_int" | "store" => (format!("kir_dec_{}", op), "", "", false),
        "cmp" => ("kir_dec_cmp".to_owned(), "", "", true),
        _ => ("kir_dec_to_int".to_owned(), "", "", false),
    };
    let _ = (extra_decl, extra_arg);
    let binary = matches!(op, "add" | "sub" | "mul" | "div" | "cmp");
    let mode = match op {
        "trunc" => Some(0),
        "floor" => Some(1),
        "ceil" => Some(2),
        "half_even" => Some(3),
        _ => None,
    };
    let mut text = format!(
        ".visible .entry t_{op}(\n    .param .u64 pa,\n    .param .u64 pb,\n    .param .u64 po,\n    .param .u32 pn\n)\n.maxntid 64, 1, 1\n{{\n"
    );
    text.push_str(
        "    .reg .b64 %rd<24>;\n    .reg .b32 %r<24>;\n    .reg .pred %p<4>;\n    \
         ld.param.u64 %rd1, [pa];\n    ld.param.u64 %rd2, [pb];\n    ld.param.u64 %rd3, [po];\n    \
         ld.param.u32 %r1, [pn];\n    cvta.to.global.u64 %rd1, %rd1;\n    \
         cvta.to.global.u64 %rd2, %rd2;\n    cvta.to.global.u64 %rd3, %rd3;\n    \
         mov.u32 %r2, %ctaid.x;\n    mov.u32 %r3, %ntid.x;\n    mov.u32 %r4, %tid.x;\n    \
         mad.lo.u32 %r5, %r2, %r3, %r4;\n    setp.ge.u32 %p1, %r5, %r1;\n    @%p1 bra $done;\n    \
         mad.wide.u32 %rd4, %r5, 24, %rd1;\n    mad.wide.u32 %rd5, %r5, 24, %rd2;\n    \
         mad.wide.u32 %rd6, %r5, 24, %rd3;\n",
    );
    for (reg, name, base) in [("a", "x", "%rd4"), ("b", "y", "%rd5")] {
        let _ = reg;
        let (lo, hi, scale, bad) = match name {
            "x" => ("%rd7", "%rd8", "%r6", "%r7"),
            _ => ("%rd9", "%rd10", "%r8", "%r9"),
        };
        text.push_str(&format!(
            "    ld.global.u64 {lo}, [{base}];\n    ld.global.u64 {hi}, [{base}+8];\n    \
             ld.global.u32 {scale}, [{base}+16];\n    ld.global.u32 {bad}, [{base}+20];\n"
        ));
    }
    text.push_str("    {\n        .param .align 8 .b8 ka[24];\n");
    if binary {
        text.push_str("        .param .align 8 .b8 kb[24];\n");
    }
    if mode.is_some() {
        text.push_str("        .param .b32 km;\n        .param .b32 ku;\n");
    }
    if returns_word {
        text.push_str("        .param .b32 kr;\n");
    } else {
        text.push_str("        .param .align 8 .b8 kr[24];\n");
    }
    text.push_str(
        "        st.param.b64 [ka], %rd7;\n        st.param.b64 [ka+8], %rd8;\n        \
         st.param.b32 [ka+16], %r6;\n        st.param.b32 [ka+20], %r7;\n",
    );
    if binary {
        text.push_str(
            "        st.param.b64 [kb], %rd9;\n        st.param.b64 [kb+8], %rd10;\n        \
             st.param.b32 [kb+16], %r8;\n        st.param.b32 [kb+20], %r9;\n",
        );
    }
    let mut args = String::from("ka");
    if binary {
        args.push_str(", kb");
    }
    if let Some(mode) = mode {
        text.push_str(&format!(
            "        mov.u32 %r10, {mode};\n        st.param.b32 [km], %r10;\n        \
             mov.u32 %r10, 0;\n        st.param.b32 [ku], %r10;\n"
        ));
        args.push_str(", km, ku");
    }
    text.push_str(&format!("        call.uni (kr), {function}, ({args});\n"));
    if returns_word {
        text.push_str(
            "        ld.param.b32 %r11, [kr];\n        mov.u64 %rd11, 0;\n        \
             mov.u32 %r12, 0;\n        mov.u64 %rd12, 0;\n    }\n",
        );
        text.push_str(
            "    st.global.u32 [%rd6], %r11;\n    st.global.u32 [%rd6+4], %r12;\n    \
             st.global.u64 [%rd6+8], %rd12;\n    st.global.u64 [%rd6+16], %rd12;\n",
        );
    } else {
        text.push_str(
            "        ld.param.b64 %rd11, [kr];\n        ld.param.b64 %rd12, [kr+8];\n        \
             ld.param.b32 %r11, [kr+16];\n        ld.param.b32 %r12, [kr+20];\n    }\n",
        );
        text.push_str(
            "    st.global.u64 [%rd6], %rd11;\n    st.global.u64 [%rd6+8], %rd12;\n    \
             st.global.u32 [%rd6+16], %r11;\n    st.global.u32 [%rd6+20], %r12;\n",
        );
    }
    text.push_str("$done:\n    ret;\n}\n");
    text
}

/// The library and one harness entry per operation, as a module.
fn harness_module() -> String {
    let mut text = String::from(".version 7.8\n.target sm_80\n.address_size 64\n\n");
    text.push_str(&faber_emit_cuda::decimal::library());
    for op in OPERATIONS {
        text.push('\n');
        text.push_str(&harness_entry(op));
    }
    text
}

#[test]
fn the_library_and_its_harness_lint() {
    let text = harness_module();
    lint(&text).unwrap_or_else(|error| panic!("{error}"));
}

fn encode(records: &[(Decimal, Decimal)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(records.len() as u32).to_le_bytes());
    for (a, _) in records {
        out.extend_from_slice(&a.to_bytes());
    }
    for (_, b) in records {
        out.extend_from_slice(&b.to_bytes());
    }
    out
}

/// What each operation must write for a record. A flagged result's mantissa
/// is unspecified, so the comparison reads it only when the flag is clear.
fn expected(records: &[(Decimal, Decimal)]) -> Vec<Vec<[u8; 24]>> {
    OPERATIONS
        .iter()
        .map(|op| {
            records
                .iter()
                .map(|(a, b)| oracle_result(op, *a, *b))
                .collect()
        })
        .collect()
}

/// Whether a library result agrees with the oracle's. A flagged result's
/// mantissa is unspecified, so it is read only when the flag is clear.
fn results_agree(op: &str, got: [u8; 24], want: [u8; 24]) -> bool {
    if op == "cmp" {
        return got[..4] == want[..4];
    }
    let (got, want) = (Decimal::from_bytes(got), Decimal::from_bytes(want));
    got.bad == want.bad && (got.bad || (got.value == want.value && got.scale == want.scale))
}

/// The library run in the PTX simulator over every record, against the oracle.
#[test]
fn the_library_matches_the_oracle_in_the_simulator() {
    let module = Module::parse(&faber_emit_cuda::decimal::library());
    let records = records();
    let mut failures = Vec::new();
    let mut good = std::collections::BTreeMap::new();
    for op in OPERATIONS {
        for (a, b) in &records {
            // `from_int` takes the extension of a 64-bit integer.
            if op == "from_int" && i64::try_from(a.value).is_err() {
                continue;
            }
            let mut params = vec![("a", a.to_bytes().to_vec())];
            let (function, got) = match op {
                "add" | "sub" | "mul" | "div" | "cmp" => {
                    params.push(("b", b.to_bytes().to_vec()));
                    (format!("kir_dec_{op}"), None)
                }
                "sqrt" | "neg" | "from_int" | "store" => (format!("kir_dec_{op}"), None),
                _ => {
                    let mode = ["trunc", "floor", "ceil", "half_even"]
                        .iter()
                        .position(|m| *m == op)
                        .unwrap() as u32;
                    params.push(("mode", mode.to_le_bytes().to_vec()));
                    params.push(("unsigned", 0u32.to_le_bytes().to_vec()));
                    ("kir_dec_to_int".to_owned(), None::<()>)
                }
            };
            let _ = got;
            let out = module.call(&function, &params);
            let mut got = [0u8; 24];
            got[..out.len().min(24)].copy_from_slice(&out[..out.len().min(24)]);
            let want = oracle_result(op, *a, *b);
            if op != "cmp" && !Decimal::from_bytes(want).bad {
                *good.entry(op).or_insert(0usize) += 1;
            }
            if !results_agree(op, got, want) {
                failures.push(format!(
                    "{op}({a:?}, {b:?}): library {:?}, oracle {:?}",
                    Decimal::from_bytes(got),
                    Decimal::from_bytes(want)
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} results differ, first:\n{}",
        failures.len(),
        OPERATIONS.len() * records.len(),
        failures
            .iter()
            .take(12)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
    // The vectors must exercise the arithmetic, not only the flag.
    for (op, count) in &good {
        assert!(*count >= 100, "{op}: only {count} results are not flagged");
    }
}

#[test]
fn integer_sqrt_primitive_matches_u128() {
    let module = Module::parse(&faber_emit_cuda::decimal::library());
    let mut values = vec![0u128, 1, 2, 3, 4, 15, 16, 17, u128::MAX, 1 << 127];
    for root in [3u128, 1 << 32, u64::MAX as u128] {
        let square = root * root;
        values.extend([square - 1, square, square + 1]);
    }
    let mut sample = 0x9e3779b97f4a7c15u128;
    for _ in 0..128 {
        sample = sample.wrapping_mul(0xda942042e4dd58b5).wrapping_add(1);
        values.push(sample);
    }
    for n in values {
        let mut bytes = [0u8; 24];
        bytes[..16].copy_from_slice(&n.to_le_bytes());
        let out = module.call("kir_dec_isqrt_u128", &[("a", bytes.to_vec())]);
        let mut result = [0u8; 16];
        result.copy_from_slice(&out[..16]);
        assert_eq!(u128::from_le_bytes(result), n.isqrt(), "radicand {n}");
    }
}

#[test]
fn wide_integer_sqrt_primitive_matches_square_boundaries() {
    let module = Module::parse(&faber_emit_cuda::decimal::library());
    // Multiply two u128 values using independent base-2^32 arithmetic.
    fn square(x: u128) -> [u32; 8] {
        let mut result = [0u32; 8];
        for i in 0..4 {
            let a = ((x >> (32 * i)) as u32) as u64;
            let mut carry = 0u64;
            for j in 0..4 {
                let b = ((x >> (32 * j)) as u32) as u64;
                let sum = a * b + u64::from(result[i + j]) + carry;
                result[i + j] = sum as u32;
                carry = sum >> 32;
            }
            result[i + 4] = carry as u32;
        }
        result
    }
    for root in [
        1u128,
        3,
        1 << 64,
        (1 << 100) + 17,
        i128::MAX as u128,
        u128::MAX,
    ] {
        let exact = square(root);
        for delta in [-1i8, 0, 1] {
            let mut limbs = exact;
            if delta != 0 {
                for limb in &mut limbs {
                    let (v, carry) = if delta < 0 {
                        limb.overflowing_sub(1)
                    } else {
                        limb.overflowing_add(1)
                    };
                    *limb = v;
                    if !carry {
                        break;
                    }
                }
            }
            let mut low = [0u8; 24];
            let mut high = [0u8; 24];
            for i in 0..4 {
                low[4 * i..4 * i + 4].copy_from_slice(&limbs[i].to_le_bytes());
                high[4 * i..4 * i + 4].copy_from_slice(&limbs[i + 4].to_le_bytes());
            }
            let out = module.call(
                "kir_dec_isqrt_u256",
                &[("low", low.to_vec()), ("high", high.to_vec())],
            );
            let got = u128::from_le_bytes(out[..16].try_into().unwrap());
            assert_eq!(
                got,
                if delta < 0 { root - 1 } else { root },
                "root {root} delta {delta}"
            );
        }
    }
}

/// Planted `kir_dec_sqrt` cases against `radix_kir::decimal::sqrt`: perfect
/// squares, irrational roots, rounding boundaries (`rem == lo` vs `rem == lo+1`
/// for even and odd `lo`), non-scale-8 operands (scales 0, 1, 7, 9, 16, 37,
/// 38, 39, 40, 76), radicands past 254 and 256 bits, zero at high scales,
/// negative inputs, and sticky `bad` propagation.
#[test]
fn decimal_sqrt_matches_the_oracle_in_the_simulator() {
    let module = Module::parse(&faber_emit_cuda::decimal::library());
    let ok = |value: i128, scale: u32| Decimal {
        value,
        scale,
        bad: false,
    };
    let bad = |value: i128, scale: u32| Decimal {
        value,
        scale,
        bad: true,
    };
    let cases = [
        // Zero across scales, including >= 77 and u32::MAX (must stay ok(0, scale)).
        ok(0, 0),
        ok(0, 1),
        ok(0, 8),
        ok(0, 16),
        ok(0, 38),
        ok(0, 76),
        ok(0, 77),
        ok(0, 200),
        ok(0, u32::MAX),
        // Perfect squares at scale 8 and other scales.
        ok(1, 0),
        ok(4, 0),
        ok(9, 0),
        ok(10_000, 0),
        ok(10_201, 0),
        ok(100_000_000, 8),
        ok(400_000_000, 8),
        ok(225_000_000, 8),
        ok(1, 8),
        ok(100, 8),
        ok(1_000_000_000, 9),
        ok(4_000_000_000, 9),
        ok(10_000_000_000_000_000, 16),
        ok(22_500_000_000_000_000, 16),
        // Irrational roots at scale 8 and non-scale-8 operands (wide products).
        ok(200_000_000, 8),
        ok(300_000_000, 8),
        ok(50_000_000, 8),
        ok(1_000_000_000, 8),
        ok(12_345_678_901_234, 8),
        ok(20_000_000_000_000_000, 16),
        ok(3_000_000_000, 9),
        ok(729, 48),
        ok(730, 48),
        // Rounding boundary: rem == lo (rounds down) vs rem == lo + 1 (rounds up)
        // for both even and odd floor roots.
        ok(2, 0),           // lo=1 (odd), rem=1 -> down
        ok(3, 0),           // lo=1 (odd), rem=2 -> up
        ok(6, 0),           // lo=2 (even), rem=2 -> down
        ok(7, 0),           // lo=2 (even), rem=3 -> up
        ok(12, 0),          // lo=3 (odd), rem=3 -> down
        ok(13, 0),          // lo=3 (odd), rem=4 -> up
        ok(10_100, 0),      // lo=100 (even), rem=100 -> down
        ok(10_101, 0),      // lo=100 (even), rem=101 -> up
        ok(10_302, 0),      // lo=101 (odd), rem=101 -> down
        ok(10_303, 0),      // lo=101 (odd), rem=102 -> up
        ok(2, 1),           // lo=4 (even), rem=4 -> down
        ok(3, 1),           // lo=5 (odd), rem=5 -> down
        ok(99_999_999, 8),  // lo=99_999_999 (odd), rem=lo -> down
        ok(100_000_001, 8), // lo=100_000_000 (even), rem=lo -> down
        // Scales straddling MAX_POWER = 38 and pushing radicand near/past 2^254 & 2^256.
        ok(1, 37),
        ok(1, 38),
        ok(1, 39),
        ok(1, 40),
        ok(1, 75),
        ok(1, 76),
        ok(2, 76),   // 2 * 10^76 < 2^254 -> ok
        ok(3, 76),   // 3 * 10^76 in [2^254, 2^256) -> bad
        ok(10, 76),  // 10^77 in [2^255, 2^256) -> bad
        ok(100, 76), // 10^78 > 2^256 -> bad
        // Exact i128::MAX boundary at scale 39 (254-bit ok vs 255-bit bad).
        ok(28_948_022_309_329_048_855_892_746_252_171_976_963, 39),
        ok(28_948_022_309_329_048_855_892_746_252_171_976_964, 39),
        ok(i128::MAX, 0),
        ok(i128::MAX, 8),
        ok(i128::MAX, 38),
        ok(i128::MAX, 39),
        ok(i128::MAX, 76),
        // Scale >= 77 with nonzero mantissa -> bad.
        ok(1, 77),
        ok(1, 200),
        ok(1, u32::MAX),
        // Negative inputs -> bad (preserving scale).
        ok(-1, 0),
        ok(-1, 8),
        ok(-400_000_000, 8),
        ok(-1, 77),
        ok(-1, u32::MAX),
        ok(i128::MIN, 0),
        ok(i128::MIN, 8),
        // Sticky bad flag propagation (even on zero or positive perfect squares).
        bad(0, 8),
        bad(0, 200),
        bad(400_000_000, 8),
        bad(-1, 8),
    ];
    for a in cases {
        let out = module.call("kir_dec_sqrt", &[("a", a.to_bytes().to_vec())]);
        let mut got = [0u8; 24];
        got.copy_from_slice(&out);
        let want = oracle::sqrt(a).to_bytes();
        assert!(
            results_agree("sqrt", got, want),
            "sqrt({a:?}): library {:?}, oracle {:?}",
            Decimal::from_bytes(got),
            Decimal::from_bytes(want)
        );
    }
}

/// Focus normalization's reciprocal and one-word ladder through the same
/// arithmetic entry points that call it, against the unchanged decimal oracle.
#[test]
fn normalization_sweep_matches_the_oracle_in_the_simulator() {
    let library = faber_emit_cuda::decimal::library();
    assert!(!library.contains("rem.u64"), "{library}");
    let module = Module::parse(&library);
    let mut values = Vec::new();
    for k in [1i128, 5] {
        for digits in 0..=20 {
            let magnitude = k * 10i128.pow(digits);
            values.extend([magnitude, -magnitude]);
        }
    }
    for digits in 0..=18 {
        let magnitude = (1i128 << 64) * 10i128.pow(digits);
        values.extend([magnitude, -magnitude]);
    }
    values.push(i128::MIN);
    let one = Decimal {
        value: 1,
        scale: 0,
        bad: false,
    };
    let mut failures = Vec::new();
    for value in values {
        for scale in 8..=40 {
            let a = Decimal {
                value,
                scale,
                bad: false,
            };
            let zero = Decimal {
                value: 0,
                scale,
                bad: false,
            };
            for (op, function, b) in [("mul", "kir_dec_mul", one), ("add", "kir_dec_add", zero)] {
                let got = module.call(
                    function,
                    &[("a", a.to_bytes().to_vec()), ("b", b.to_bytes().to_vec())],
                );
                let mut bytes = [0u8; 24];
                bytes[..got.len().min(24)].copy_from_slice(&got[..got.len().min(24)]);
                let want = if op == "mul" {
                    oracle::mul(a, b).to_bytes()
                } else {
                    oracle::add(a, b).to_bytes()
                };
                if !results_agree(op, bytes, want) {
                    failures.push(format!(
                        "{op}({a:?}, {b:?}): library {:?}, oracle {:?}",
                        Decimal::from_bytes(bytes),
                        Decimal::from_bytes(want)
                    ));
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} normalization results differ, first:\n{}",
        failures.len(),
        failures
            .iter()
            .take(12)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

/// Division over every divisor limb count, every normalising shift and the
/// residual cases where the quotient estimate overshoots by one so the divisor
/// is added back (D6): each quotient and remainder through `div` against the
/// oracle. A one-limb divisor divides word by word; two limbs estimate from an
/// exact pair of limbs; three and four limbs carry the add-back.
#[test]
fn division_sweep_matches_the_oracle_in_the_simulator() {
    let module = Module::parse(&faber_emit_cuda::decimal::library());
    let at = |value: i128| Decimal {
        value,
        scale: 0,
        bad: false,
    };
    let divid = [
        0i128,
        1,
        7,
        1_000_000_007,
        (1 << 32) - 1,
        1 << 32,
        0x8000_0000_0000_0001,
        (1 << 64) - 1,
        1 << 64,
        0x8000_0000_0000_0000_0000_0001,
        0xffff_ffff_0000_0000_0000_0001,
        1 << 96,
        0x7fff_ffff_ffff_ffff_ffff_ffff_ffff_ffff,
        i128::MAX,
        // The D6 dividends below, and one just under them.
        0xffff_fffe_0000_0001_ffff_fffd - 1,
        0x2468_ac00_0000_0001_ffff_ffff_ffff_fffd - 1,
    ];
    let divisors = [
        // One limb.
        3i128,
        0xffff_fffb,
        // Two limbs, the highest limb at and below the top bit of the word.
        0x8000_0000_0000_0001,
        0xffff_ffff_ffff_ffff,
        1 << 32,
        (1 << 32) + 1,
        // Three limbs.
        0x8000_0000_0000_0000_0000_0001,
        0xffff_ffff_0000_0000_ffff_ffff,
        1 << 64,
        0x7fff_ffff_0000_0000_ffff_ffff,
        // Four limbs, the highest limb at and below the top bit of the word.
        i128::MIN,
        0x7fff_ffff_ffff_ffff_ffff_ffff_ffff_ffff,
        1 << 96,
        0x1234_5600_0000_00ff_ffff_ffff_ffff_ffff,
        // The D6 divisors: the estimate overshoots and the divisor is added
        // back, at `s` of 0, 1, 11 and 31.
        0x8000_0000_ffff_ffff_ffff_ffff,
        0x7fff_ffff_0000_0000_ffff_ffff,
        0x1234_5600_0000_00ff_ffff_ffff,
        0x0000_0001_0000_0000_ffff_ffff,
        0x1234_5600_0000_00ff_ffff_ffff_ffff_ffff,
    ];
    let mut failures = Vec::new();
    let mut tested = 0;
    for dividend in divid {
        for divisor in divisors {
            let mut signs = vec![dividend];
            if dividend != i128::MIN {
                signs.push(-dividend);
            }
            for sign in signs {
                let (a, b) = (at(sign), at(divisor));
                let out = module.call(
                    "kir_dec_div",
                    &[("a", a.to_bytes().to_vec()), ("b", b.to_bytes().to_vec())],
                );
                let mut got = [0u8; 24];
                got[..out.len().min(24)].copy_from_slice(&out[..out.len().min(24)]);
                let want = oracle::div(a, b).to_bytes();
                tested += 1;
                if !results_agree("div", got, want) {
                    failures.push(format!(
                        "div({a:?}, {b:?}): library {:?}, oracle {:?}",
                        Decimal::from_bytes(got),
                        Decimal::from_bytes(want)
                    ));
                }
            }
        }
    }
    assert!(tested > 500, "only {tested} divisions");
    assert!(
        failures.is_empty(),
        "{} divisions differ, first:\n{}",
        failures.len(),
        failures
            .iter()
            .take(12)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

/// `store` and `to_integer` divide by 10^k, so a sweep over the scales above 8
/// runs the reciprocal path for k of 1 to 9 and the limb algorithm above it:
/// every result against the oracle.
#[test]
fn powers_of_ten_divide_the_oracle_at_every_scale() {
    let module = Module::parse(&faber_emit_cuda::decimal::library());
    let magnitudes = [
        0i128,
        1,
        7,
        5,
        250_000_000,
        (1 << 32) - 1,
        1 << 32,
        (1 << 64) - 1,
        1 << 64,
        0x8000_0000_0000_0000_0000_0001,
        0xffff_ffff_0000_0000_0000_0001,
        i128::MAX,
        i128::MIN,
        0x1234_5600_0000_00ff_ffff_ffff_ffff_ffff,
    ];
    let mut failures = Vec::new();
    let mut tested = 0;
    for magnitude in magnitudes {
        for scale in 9..=46u32 {
            let mut signs = vec![magnitude];
            if magnitude != i128::MIN {
                signs.push(-magnitude);
            }
            for value in signs {
                let a = Decimal {
                    value,
                    scale,
                    bad: false,
                };
                let bytes = a.to_bytes().to_vec();
                let stored = module.call("kir_dec_store", &[("a", bytes.clone())]);
                let mut got = [0u8; 24];
                got.copy_from_slice(&stored);
                let want = oracle::store(a).to_bytes();
                tested += 1;
                if !results_agree("store", got, want) {
                    failures.push(format!(
                        "store({a:?}): library {:?}, oracle {:?}",
                        Decimal::from_bytes(got),
                        Decimal::from_bytes(want)
                    ));
                }
                for (mode, rounding) in [
                    (0u32, DecimalRounding::Trunc),
                    (3, DecimalRounding::HalfEven),
                ] {
                    let whole = module.call(
                        "kir_dec_to_int",
                        &[
                            ("a", bytes.clone()),
                            ("mode", mode.to_le_bytes().to_vec()),
                            ("unsigned", 0u32.to_le_bytes().to_vec()),
                        ],
                    );
                    let mut got = [0u8; 24];
                    got.copy_from_slice(&whole);
                    let want = oracle::to_integer(a, rounding, false).to_bytes();
                    tested += 1;
                    if !results_agree("trunc", got, want) {
                        failures.push(format!(
                            "to_int({a:?}, {mode}): library {:?}, oracle {:?}",
                            Decimal::from_bytes(got),
                            Decimal::from_bytes(want)
                        ));
                    }
                }
            }
        }
    }
    assert!(tested > 1000, "only {tested} conversions");
    assert!(
        failures.is_empty(),
        "{} conversions differ, first:\n{}",
        failures.len(),
        failures
            .iter()
            .take(12)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

/// A division costs one 64-bit divide per quotient limb, so the widest record
/// stays far below the 128 shift-and-subtract steps it replaced.
#[test]
fn a_division_stays_under_its_step_bound() {
    let module = Module::parse(&faber_emit_cuda::decimal::library());
    let at = |value: i128| Decimal {
        value,
        scale: 0,
        bad: false,
    };
    // The worst case: a four-limb divisor under a four-limb dividend leaves the
    // longest unrolled quotient chain, and a three-limb divisor runs three
    // quotient limbs.
    let mut worst = 0;
    let mut record = None;
    for (a, b) in [
        (at(i128::MAX), at(1 << 96)),
        (at(i128::MAX), at(0x8000_0000_0000_0000_0000_0001)),
        (
            at(0xffff_ffff_0000_0000_0000_0001),
            at(0x8000_0000_0000_0001),
        ),
        (at(0x7fff_ffff_ffff_ffff_ffff_ffff_ffff_ffff), at(1 << 64)),
        (at(i128::MAX), at(i128::MIN)),
        (at(i128::MAX), at(0xffff_ffff)),
        (
            at(0x8000_0000_0000_0000_0000_0001),
            at(0x8000_0000_0000_0001),
        ),
        (at(i128::MAX), at(0x1234_5600_0000_00ff_ffff_ffff)),
    ] {
        let (_, steps) = module.call_steps(
            "kir_dec_div",
            &[("a", a.to_bytes().to_vec()), ("b", b.to_bytes().to_vec())],
        );
        if steps > worst {
            worst = steps;
            record = Some((a, b));
        }
    }
    // The shift-and-subtract division ran 128 iterations of about 20
    // instructions; the limb algorithm measured 370 at worst, under a sixth of
    // that, so this bound leaves a margin without losing the improvement.
    assert!(
        worst < 420,
        "kir_dec_div ran {worst} steps on {record:?}, not under 420"
    );
}

/// Zero and tiny values at scales past the carrier's power table, and scales
/// whose sums leave `u32`: every operation of the library against the oracle.
#[test]
fn high_scales_and_zero_match_the_oracle_in_the_simulator() {
    let module = Module::parse(&faber_emit_cuda::decimal::library());
    let at = |value: i128, scale: u32| Decimal {
        value,
        scale,
        bad: false,
    };
    let operands = [
        at(0, 8),
        at(0, 0),
        at(0, 48),
        at(0, 200),
        at(1, 48),
        at(-1, 48),
        at(1, 39),
        at(-1, 39),
        at(i128::MAX, 40),
        at(i128::MIN, 47),
        at(i128::MIN, 100),
        at(5, 46),
        at(10i128.pow(38), 46),
        at(3, 1 << 31),
        at(1, u32::MAX),
        at(-1, u32::MAX),
        at(0, u32::MAX),
        at(1, u32::MAX - 7),
        at(7, 8),
        at(-7, 1),
        at(250_000_000, 8),
    ];
    let mut failures = Vec::new();
    for a in operands {
        for b in operands {
            for op in OPERATIONS {
                let mut params = vec![("a", a.to_bytes().to_vec())];
                let function = match op {
                    "add" | "sub" | "mul" | "div" | "cmp" => {
                        params.push(("b", b.to_bytes().to_vec()));
                        format!("kir_dec_{op}")
                    }
                    "sqrt" | "neg" | "store" => format!("kir_dec_{op}"),
                    "from_int" => continue,
                    _ => {
                        let mode = ["trunc", "floor", "ceil", "half_even"]
                            .iter()
                            .position(|m| *m == op)
                            .unwrap() as u32;
                        params.push(("mode", mode.to_le_bytes().to_vec()));
                        params.push(("unsigned", 0u32.to_le_bytes().to_vec()));
                        "kir_dec_to_int".to_owned()
                    }
                };
                let out = module.call(&function, &params);
                let mut got = [0u8; 24];
                got[..out.len().min(24)].copy_from_slice(&out[..out.len().min(24)]);
                let want = oracle_result(op, a, b);
                if !results_agree(op, got, want) {
                    failures.push(format!(
                        "{op}({a:?}, {b:?}): library {:?}, oracle {:?}",
                        Decimal::from_bytes(got),
                        Decimal::from_bytes(want)
                    ));
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} results differ, first:\n{}",
        failures.len(),
        failures
            .iter()
            .take(12)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

/// An unsigned conversion differs from the signed one only in its range.
#[test]
fn an_unsigned_conversion_ranges_over_u64() {
    let module = Module::parse(&faber_emit_cuda::decimal::library());
    for value in [
        0i128,
        5,
        -5,
        i128::from(u64::MAX),
        i128::from(u64::MAX) + 1,
        -1,
    ] {
        for scale in [0u32, 8] {
            let a = Decimal {
                value: value * 10i128.pow(scale),
                scale,
                bad: false,
            };
            let out = module.call(
                "kir_dec_to_int",
                &[
                    ("a", a.to_bytes().to_vec()),
                    ("mode", 0u32.to_le_bytes().to_vec()),
                    ("unsigned", 1u32.to_le_bytes().to_vec()),
                ],
            );
            let mut got = [0u8; 24];
            got.copy_from_slice(&out);
            let want = oracle::to_integer(a, DecimalRounding::Trunc, true).to_bytes();
            assert!(results_agree("trunc", got, want), "{a:?}");
        }
    }
}

/// Write the harness inputs where the driver reads them. A no-op unless
/// `KIR_DECIMAL_GPU_DIR` is set.
#[test]
fn write_gpu_vectors() {
    let Some(dir) = std::env::var_os("KIR_DECIMAL_GPU_DIR") else {
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    std::fs::create_dir_all(&dir).unwrap();
    let records = records();
    std::fs::write(dir.join("module.ptx"), harness_module()).unwrap();
    std::fs::write(dir.join("inputs.bin"), encode(&records)).unwrap();
    std::fs::write(dir.join("operations.txt"), OPERATIONS.join("\n")).unwrap();
    // A printed kernel, for `ptxas -arch=sm_80` as the syntax check.
    std::fs::write(dir.join("kernel.ptx"), arithmetic()).unwrap();
}

/// Compare the driver's `results.bin` with the oracle. A no-op unless
/// `KIR_DECIMAL_GPU_DIR` holds one.
#[test]
fn check_gpu_results() {
    let Some(dir) = std::env::var_os("KIR_DECIMAL_GPU_DIR") else {
        return;
    };
    let Ok(results) = std::fs::read(std::path::Path::new(&dir).join("results.bin")) else {
        return;
    };
    let records = records();
    let expected = expected(&records);
    let mut failures = Vec::new();
    for (op_index, op) in OPERATIONS.iter().enumerate() {
        for (index, (a, b)) in records.iter().enumerate() {
            // `from_int` takes the extension of a 64-bit integer, as in the
            // simulator test: a wider record is outside its contract.
            if *op == "from_int" && i64::try_from(a.value).is_err() {
                continue;
            }
            let at = (op_index * records.len() + index) * 24;
            let mut got = [0u8; 24];
            got.copy_from_slice(&results[at..at + 24]);
            let want = expected[op_index][index];
            let (got_d, want_d) = (Decimal::from_bytes(got), Decimal::from_bytes(want));
            let same = results_agree(op, got, want);
            if !same {
                failures.push(format!(
                    "{op}({a:?}, {b:?}): gpu {got_d:?}, oracle {want_d:?}"
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} results differ, first:\n{}",
        failures.len(),
        OPERATIONS.len() * records.len(),
        failures
            .iter()
            .take(12)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}
