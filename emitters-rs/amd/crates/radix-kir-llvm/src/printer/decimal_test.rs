//! The LLVM decimal helper library against the reference (`radix_kir::decimal`).
//!
//! The library's functions run on the host through `lli`, over a spread of
//! operands (carrier edges, scales past the carrier's powers of ten, ties), and
//! each result must equal the reference's; a bad result is compared by its flag
//! alone, because the value of a bad decimal is unspecified. The AMDGCN and
//! NVPTX backends compile the whole library with `llc` with no library call.

use super::HELPERS;
use radix_kir::decimal::{self, Decimal, DecimalRounding};
use std::io::Write;
use std::process::{Command, Stdio};

fn tool(name: &str) -> Option<std::path::PathBuf> {
    let from_path = std::env::var_os("PATH")
        .into_iter()
        .flat_map(|paths| std::env::split_paths(&paths).collect::<Vec<_>>())
        .map(|dir| dir.join(name))
        .find(|path| path.is_file());
    from_path.or_else(|| {
        let brew = std::path::PathBuf::from("/opt/homebrew/opt/llvm/bin").join(name);
        brew.is_file().then_some(brew)
    })
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 11
    }

    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        let index = usize::try_from(self.next() % items.len() as u64).unwrap();
        items[index]
    }
}

fn operands() -> Vec<Decimal> {
    let mantissas: [i128; 17] = [
        0,
        1,
        -1,
        5,
        -5,
        15,
        25,
        12_345_678_901_234_567_890,
        i128::from(i64::MAX),
        i128::from(i64::MIN),
        100_000_000_000_000_000_005,
        10i128.pow(37),
        -(10i128.pow(37)),
        i128::MAX / 3,
        i128::MIN / 3,
        999_999_999_999,
        123_456_789,
    ];
    let scales = [
        0u32,
        1,
        8,
        9,
        16,
        17,
        24,
        37,
        38,
        39,
        40,
        47,
        200,
        1 << 31,
        u32::MAX,
    ];
    let mut out = Vec::new();
    for mantissa in mantissas {
        for scale in scales {
            out.push(Decimal {
                value: mantissa,
                scale,
                bad: false,
            });
        }
    }
    out
}

fn constant(d: Decimal) -> String {
    format!(
        "%kir.d {{ i128 {}, i32 {}, i32 {} }}",
        d.value,
        d.scale,
        u32::from(d.bad)
    )
}

/// The driver module: the library, two operand arrays and a loop printing one
/// `lo hi scale bad` line per pair for `call`, an IR fragment over `%a` and `%b`
/// that defines `%res` (a `%kir.d`).
fn driver(pairs: &[(Decimal, Decimal)], call: &str) -> String {
    let array = |pick: fn(&(Decimal, Decimal)) -> Decimal| {
        pairs
            .iter()
            .map(|pair| constant(pick(pair)))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let n = pairs.len();
    format!(
        "{HELPERS}\n\
         declare i32 @printf(ptr, ...)\n\
         @fmt = private constant [17 x i8] c\"%llu %llu %u %u\\0A\\00\"\n\
         @PA = private constant [{n} x %kir.d] [{}]\n\
         @PB = private constant [{n} x %kir.d] [{}]\n\
         define i32 @main() {{\n\
         entry:\n  br label %loop\n\
         loop:\n  %i = phi i64 [ 0, %entry ], [ %i2, %loop ]\n  \
         %pa = getelementptr [{n} x %kir.d], ptr @PA, i64 0, i64 %i\n  \
         %pb = getelementptr [{n} x %kir.d], ptr @PB, i64 0, i64 %i\n  \
         %a = load %kir.d, ptr %pa\n  %b = load %kir.d, ptr %pb\n  \
         {call}\n  \
         %v = extractvalue %kir.d %res, 0\n  %s = extractvalue %kir.d %res, 1\n  %bad = extractvalue %kir.d %res, 2\n  \
         %lo = trunc i128 %v to i64\n  %sh = lshr i128 %v, 64\n  %hi = trunc i128 %sh to i64\n  \
         %p = call i32 (ptr, ...) @printf(ptr @fmt, i64 %lo, i64 %hi, i32 %s, i32 %bad)\n  \
         %i2 = add i64 %i, 1\n  %more = icmp ult i64 %i2, {n}\n  br i1 %more, label %loop, label %done\n\
         done:\n  ret i32 0\n}}\n",
        array(|pair| pair.0),
        array(|pair| pair.1),
    )
}

fn run(lli: &std::path::Path, module: &str) -> Vec<Decimal> {
    let mut child = Command::new(lli)
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn lli");
    child
        .stdin
        .take()
        .expect("lli stdin")
        .write_all(module.as_bytes())
        .expect("write the module");
    let output = child.wait_with_output().expect("lli runs");
    assert!(
        output.status.success(),
        "lli failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout)
        .expect("utf-8 output")
        .lines()
        .map(|line| {
            let mut words = line.split(' ');
            let lo: u64 = words.next().unwrap().parse().unwrap();
            let hi: u64 = words.next().unwrap().parse().unwrap();
            Decimal {
                value: i128::from_ne_bytes(((u128::from(hi) << 64) | u128::from(lo)).to_ne_bytes()),
                scale: words.next().unwrap().parse().unwrap(),
                bad: words.next().unwrap().parse::<u32>().unwrap() != 0,
            }
        })
        .collect()
}

fn check(
    lli: &std::path::Path,
    name: &str,
    call: &str,
    reference: impl Fn(Decimal, Decimal) -> Decimal,
) {
    let all = operands();
    let mut rng = Rng(0x5eed);
    let mut pairs: Vec<(Decimal, Decimal)> = (0..4000)
        .map(|_| (rng.pick(&all), rng.pick(&all)))
        .collect();
    // Every value against a few of the carrier's edges.
    for value in &all {
        pairs.push((*value, all[0]));
        pairs.push((all[0], *value));
        pairs.push((
            *value,
            Decimal {
                value: 3,
                scale: 0,
                bad: false,
            },
        ));
    }
    let got = run(lli, &driver(&pairs, call));
    assert_eq!(got.len(), pairs.len(), "{name}: one line per pair");
    for ((a, b), got) in pairs.iter().zip(got) {
        let want = reference(*a, *b);
        let same = if want.bad {
            got.bad
        } else {
            !got.bad && got.value == want.value && got.scale == want.scale
        };
        assert!(
            same,
            "{name}({a:?}, {b:?}): the library gave {got:?}, the reference {want:?}"
        );
    }
}

#[test]
#[ignore = "toolchain test: spawns lli; run with scripta/toolchain-tests"]
fn the_llvm_decimal_library_matches_the_reference() {
    let Some(lli) = tool("lli") else {
        panic!("lli is not on PATH");
    };
    let binary = |name: &'static str| {
        move |a: &str, b: &str| {
            format!("%res = call %kir.d @kir.dec.{name}(%kir.d {a}, %kir.d {b})")
        }
    };
    check(&lli, "add", &binary("add")("%a", "%b"), decimal::add);
    check(&lli, "sub", &binary("sub")("%a", "%b"), decimal::sub);
    check(&lli, "mul", &binary("mul")("%a", "%b"), decimal::mul);
    check(&lli, "div", &binary("div")("%a", "%b"), decimal::div);
    check(
        &lli,
        "neg",
        "%res = call %kir.d @kir.dec.neg(%kir.d %a)",
        |a, _| decimal::neg(a),
    );
    check(
        &lli,
        "store",
        "%res = call %kir.d @kir.dec.store(%kir.d %a)",
        |a, _| decimal::store(a),
    );
    check(
        &lli,
        "cmp",
        "%o = call i32 @kir.dec.cmp(%kir.d %a, %kir.d %b)\n  %ov = sext i32 %o to i128\n  \
         %res = call %kir.d @kir.dec.make(i128 %ov, i32 0, i32 0)",
        |a, b| Decimal {
            value: decimal::compare(a, b) as i128,
            scale: 0,
            bad: false,
        },
    );
    for (mode, rounding) in [
        (0, DecimalRounding::Trunc),
        (1, DecimalRounding::Floor),
        (2, DecimalRounding::Ceil),
        (3, DecimalRounding::HalfEven),
    ] {
        for unsigned in [false, true] {
            check(
                &lli,
                &format!("to_int mode {mode} unsigned {unsigned}"),
                &format!(
                    "%res = call %kir.d @kir.dec.to_int(%kir.d %a, i32 {mode}, i1 {unsigned})"
                ),
                move |a, _| decimal::to_integer(a, rounding, unsigned),
            );
        }
    }
}

#[test]
#[ignore = "toolchain test: spawns lli; run with scripta/toolchain-tests"]
fn decimal_sqrt_helper_matches_the_reference() {
    let lli = tool("lli").expect("lli is not on PATH");
    let values = [
        (0, u32::MAX, false),
        (2, 0, false),
        (3, 0, false),
        (2, 1, false),
        (25, 1, false),
        (1, 76, false),
        (1, 77, false),
        (i128::MAX, 38, false),
        (i128::MAX, 76, false),
        (-1, 8, false),
        (4, 0, true),
    ];
    let mut pairs: Vec<_> = values
        .into_iter()
        .map(|(value, scale, bad)| {
            let a = Decimal { value, scale, bad };
            (a, a)
        })
        .collect();
    let mut rng = Rng(0x874da);
    for _ in 0..200 {
        let a = Decimal {
            value: i128::from(rng.next()),
            scale: (rng.next() % 78) as u32,
            bad: false,
        };
        pairs.push((a, a));
    }
    let got = run(
        &lli,
        &driver(&pairs, "%res = call %kir.d @kir.dec.sqrt(%kir.d %a)"),
    );
    assert_eq!(got[1].value, 1); // sqrt(2), rounded at scale zero
    assert_eq!(got[2].value, 2); // sqrt(3), rounded at scale zero
    assert_eq!(got[3].value, 4); // sqrt(0.2), rounded at scale one
    assert!(got[9].bad); // negative operand
    assert!(got[10].bad); // sticky bad operand
    assert_eq!(got.len(), pairs.len());
    for ((a, _), result) in pairs.into_iter().zip(got) {
        let expected = decimal::sqrt(a);
        assert_eq!(result.bad, expected.bad, "{a:?}");
        if !expected.bad {
            assert_eq!(result, expected, "{a:?}");
        }
    }
}

#[test]
#[ignore = "toolchain test: spawns llc; run with scripta/toolchain-tests"]
fn the_decimal_library_compiles_for_both_gpus_with_no_library_call() {
    let Some(llc) = tool("llc") else {
        panic!("llc is not on PATH");
    };
    let kernel = |triple: &str, entry: &str, space: &str| {
        format!(
            "{HELPERS}\n\
             define {entry} void @k(ptr{space} %p) {{\n  \
             %w = load i64, ptr{space} %p, align 8\n  \
             %a = call %kir.d @kir.dec.widen(i64 %w)\n  \
             %m = call %kir.d @kir.dec.mul(%kir.d %a, %kir.d %a)\n  \
             %q = call %kir.d @kir.dec.div(%kir.d %m, %kir.d %a)\n  \
             %r = call %kir.d @kir.dec.sqrt(%kir.d %q)\n  \
             %s = call %kir.d @kir.dec.store(%kir.d %r)\n  \
             %t = call %kir.d @kir.dec.to_int(%kir.d %s, i32 3, i1 false)\n  \
             %o = call i32 @kir.dec.cmp(%kir.d %t, %kir.d %a)\n  \
             %x = sext i32 %o to i64\n  store i64 %x, ptr{space} %p, align 8\n  ret void\n}}\n\
             ; {triple}\n"
        )
    };
    for (triple, cpu, entry, space) in [
        (
            "amdgcn-amd-amdhsa",
            "gfx942",
            "amdgpu_kernel",
            " addrspace(1)",
        ),
        ("nvptx64-nvidia-cuda", "sm_80", "", ""),
    ] {
        let module = kernel(triple, entry, space);
        let mut child = Command::new(&llc)
            .args([
                &format!("-mtriple={triple}"),
                &format!("-mcpu={cpu}"),
                "-o",
                "-",
                "-",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn llc");
        child
            .stdin
            .take()
            .expect("llc stdin")
            .write_all(module.as_bytes())
            .expect("write the module");
        let output = child.wait_with_output().expect("llc runs");
        let text = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "{triple}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        for libcall in [
            "__udivti3",
            "__umodti3",
            "__divti3",
            "__modti3",
            "__muloti4",
            "__multi3",
        ] {
            assert!(!text.contains(libcall), "{triple} calls {libcall}");
        }
    }
}

fn decimal_sqrt_fault_program(target: &radix_kir::Target, lanes: u64) -> radix_kir::Program {
    use radix_kir::build::expr::{self, decimal};
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::ir::DecimalOp;
    use radix_kir::param::Access;
    use radix_kir::{FAULT_FATAL_ARITHMETIC, KernelTier, Launch, ScalarType, Size};

    let mut k = KernelBuilder::new("decimal_sqrt");
    k.lane_domain();
    let a = k.buffer("a", ScalarType::I64, Access::Read);
    let b = k.buffer("b", ScalarType::I64, Access::Read);
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    let i = k.bind(expr::convert(expr::thread_x(), ScalarType::I64));
    let wide = |v| decimal(DecimalOp::Widen, vec![v]);
    let product = k.bind(decimal(
        DecimalOp::Mul,
        vec![wide(a.load(i.clone())), wide(b.load(i.clone()))],
    ));
    let root = k.bind(decimal(
        DecimalOp::Store,
        vec![decimal(DecimalOp::Sqrt, vec![product])],
    ));
    k.if_then(decimal(DecimalOp::IsBad, vec![root.clone()]), |k| {
        k.fault(FAULT_FATAL_ARITHMETIC, None);
    });
    k.store(
        out.at(i),
        decimal(DecimalOp::Mantissa(ScalarType::I64), vec![root]),
    );
    let mut p = ProgramBuilder::new("decimal_sqrt", target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(lanes), Size::lit(1)));
    p.build()
}

/// Collapse a printed NVPTX or AMDGCN single-workgroup kernel to host IR runnable by `lli`.
fn printed_kernel_as_host_ir(ir: &str, lanes: usize) -> String {
    let mut out = String::new();
    for line in ir.lines() {
        if line.starts_with("target ")
            || line.starts_with("attributes #0")
            || line.starts_with('!')
            || (line.starts_with("declare ")
                && (line.contains("@llvm.amdgcn.") || line.contains("@llvm.nvvm.")))
        {
            continue;
        }
        let line = line
            .replace("define amdgpu_kernel void", "define void")
            .replace(" #0", "")
            .replace("ptr addrspace(1)", "ptr")
            .replace("ptr addrspace(4)", "ptr")
            .replace("@llvm.amdgcn.workitem.id.x", "@shim.tid.x")
            .replace("@llvm.amdgcn.workgroup.id.x", "@shim.zero")
            .replace("@llvm.amdgcn.dispatch.ptr", "@shim.dispatch.ptr")
            .replace("@llvm.nvvm.read.ptx.sreg.tid.x", "@shim.tid.x")
            .replace("@llvm.nvvm.read.ptx.sreg.ntid.x", "@shim.ntid.x")
            .replace("@llvm.nvvm.read.ptx.sreg.ctaid.x", "@shim.zero");
        out.push_str(&line);
        out.push('\n');
    }
    let lo = (lanes as u16) & 0xff;
    let hi = (lanes as u16) >> 8;
    let mut packet = vec!["i8 0".to_owned(); 64];
    packet[4] = format!("i8 {lo}");
    packet[5] = format!("i8 {hi}");
    let packet = packet.join(", ");
    out.push_str(&format!(
        "@g_tid = global i32 0\n\
         @g_dispatch = constant [64 x i8] [{packet}]\n\
         define i32 @shim.tid.x() {{\n  %v = load i32, ptr @g_tid\n  ret i32 %v\n}}\n\
         define i32 @shim.ntid.x() {{\n  ret i32 {lanes}\n}}\n\
         define i32 @shim.zero() {{\n  ret i32 0\n}}\n\
         define ptr @shim.dispatch.ptr() {{\n  ret ptr @g_dispatch\n}}\n"
    ));
    out
}

/// Run the printed `@kir_decimal_sqrt` kernel over `a` and `b` via `lli`,
/// returning `(out_cells, (fault_code, fault_lane))`.
fn run_printed_sqrt_kernel(
    lli: &std::path::Path,
    printed_ir: &str,
    a: &[i64],
    b: &[i64],
    sentinel: i64,
) -> (Vec<i64>, (u32, u32)) {
    let n = a.len();
    assert_eq!(n, b.len());
    let fmt_array = |xs: &[i64]| {
        xs.iter()
            .map(|v| format!("i64 {v}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let host_ir = printed_kernel_as_host_ir(printed_ir, n);
    let init_out = vec![sentinel; n];
    let module = format!(
        "{host_ir}\n\
         declare i32 @printf(ptr, ...)\n\
         @fmt_out = private constant [6 x i8] c\"%lld\\0A\\00\"\n\
         @fmt_flt = private constant [7 x i8] c\"%u %u\\0A\\00\"\n\
         @KA = global [{n} x i64] [{}]\n\
         @KB = global [{n} x i64] [{}]\n\
         @KOUT = global [{n} x i64] [{}]\n\
         @KFLT = global [4 x i64] zeroinitializer, align 8\n\
         define i32 @main() {{\n\
         entry:\n  br label %run\n\
         run:\n  %i = phi i32 [ 0, %entry ], [ %i.next, %run ]\n  \
         store i32 %i, ptr @g_tid\n  \
         call void @kir_decimal_sqrt(ptr @KA, ptr @KB, ptr @KOUT, ptr @KFLT)\n  \
         %i.next = add i32 %i, 1\n  %more = icmp ult i32 %i.next, {n}\n  \
         br i1 %more, label %run, label %print.start\n\
         print.start:\n  br label %print\n\
         print:\n  %j = phi i64 [ 0, %print.start ], [ %j.next, %print ]\n  \
         %p = getelementptr [{n} x i64], ptr @KOUT, i64 0, i64 %j\n  \
         %v = load i64, ptr %p\n  \
         %c1 = call i32 (ptr, ...) @printf(ptr @fmt_out, i64 %v)\n  \
         %j.next = add i64 %j, 1\n  %pmore = icmp ult i64 %j.next, {n}\n  \
         br i1 %pmore, label %print, label %done\n\
         done:\n  \
         %fc = load i32, ptr @KFLT\n  \
         %flp = getelementptr [4 x i64], ptr @KFLT, i64 0, i64 1\n  \
         %fl = load i32, ptr %flp\n  \
         %c2 = call i32 (ptr, ...) @printf(ptr @fmt_flt, i32 %fc, i32 %fl)\n  \
         ret i32 0\n}}\n",
        fmt_array(a),
        fmt_array(b),
        fmt_array(&init_out),
    );
    let mut child = Command::new(lli)
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn lli");
    child
        .stdin
        .take()
        .expect("lli stdin")
        .write_all(module.as_bytes())
        .expect("write printed kernel module");
    let output = child.wait_with_output().expect("lli runs");
    assert!(
        output.status.success(),
        "lli failed: {}\n{module}",
        String::from_utf8_lossy(&output.stderr)
    );
    let lines: Vec<&str> = std::str::from_utf8(&output.stdout)
        .expect("utf-8 output")
        .lines()
        .collect();
    assert_eq!(lines.len(), n + 1, "expected {n} outputs + 1 fault line");
    let values = lines[..n]
        .iter()
        .map(|line| line.parse::<i64>().expect("i64 output"))
        .collect();
    let mut fault_words = lines[n].split(' ');
    let code: u32 = fault_words.next().unwrap().parse().unwrap();
    let lane: u32 = fault_words.next().unwrap().parse().unwrap();
    (values, (code, lane))
}

#[test]
fn printed_decimal_sqrt_kernel_binds_fault_record_on_nvptx_and_amdgcn() {
    use crate::LlvmPrinter;
    use radix_kir::Target;
    use radix_kir::printer::{BindingSource, Printer};

    for (printer, target) in [
        (LlvmPrinter::nvptx(), Target::nvptx_sm80()),
        (LlvmPrinter::amdgcn_gfx942(), Target::amdgcn_gfx942()),
    ] {
        let program = decimal_sqrt_fault_program(&target, 6);
        let printed = printer
            .print(&program, &target)
            .unwrap_or_else(|e| panic!("{}: {e}", target.id));
        let ir = printed.artifact.text().expect("LLVM IR text");
        assert!(ir.contains("call %kir.d @kir.dec.sqrt("), "{ir}");
        assert!(ir.contains("define internal %kir.d @kir.dec.sqrt("), "{ir}");
        assert!(
            printed.stages[0]
                .bindings
                .iter()
                .any(|b| b.source == BindingSource::FaultRecord),
            "{}: missing fault record binding",
            target.id
        );
    }
}

#[test]
#[ignore = "toolchain test: spawns llc and lli; run with scripta/toolchain-tests"]
fn printed_decimal_sqrt_kernel_matches_oracle_and_faults_on_both_gpus() {
    use crate::LlvmPrinter;
    use radix_kir::printer::Printer;
    use radix_kir::{FAULT_FATAL_ARITHMETIC, Target};

    let lli = tool("lli").expect("lli is not on PATH");
    let llc = tool("llc").expect("llc is not on PATH");
    const SENTINEL: i64 = -777_777_777;

    // Planted values including true non-scale-8 products (scale 16 and scale 9)
    // that do not normalize back to scale 8 before `DecimalOp::Sqrt`.
    let a = [200_000_000i64, 200_000_000, 2, 2, 1, 0];
    let b = [100_000_000i64, 150_000_000, 3, 4, 20_000_000, 100_000_000];
    let planted = [141_421_356i64, 173_205_081, 2, 3, 4_472, 0];
    for i in [2usize, 3, 4] {
        let product = decimal::mul(decimal::widen(a[i]), decimal::widen(b[i]));
        assert_ne!(product.scale, 8, "lane {i} must exercise non-scale-8 sqrt");
    }

    let fault_a = [200_000_000i64, -1, -100_000_000, 2];
    let fault_b = [100_000_000i64, 1, 100_000_000, 4];

    for (printer, target, triple, cpu) in [
        (
            LlvmPrinter::nvptx(),
            Target::nvptx_sm80(),
            "nvptx64-nvidia-cuda",
            "sm_80",
        ),
        (
            LlvmPrinter::amdgcn_gfx942(),
            Target::amdgcn_gfx942(),
            "amdgcn-amd-amdhsa",
            "gfx942",
        ),
    ] {
        let program = decimal_sqrt_fault_program(&target, a.len() as u64);
        let printed = printer
            .print(&program, &target)
            .unwrap_or_else(|e| panic!("{triple}: {e}"));
        let ir = printed.artifact.text().expect("LLVM IR text");

        // Compile the unmodified printed GPU kernel with llc and check for zero libcalls.
        let mut child = Command::new(&llc)
            .args([
                &format!("-mtriple={triple}"),
                &format!("-mcpu={cpu}"),
                "-o",
                "-",
                "-",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn llc");
        child
            .stdin
            .take()
            .expect("llc stdin")
            .write_all(ir.as_bytes())
            .expect("write printed kernel");
        let output = child.wait_with_output().expect("llc runs");
        assert!(
            output.status.success(),
            "{triple}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let asm = String::from_utf8_lossy(&output.stdout);
        for libcall in [
            "__udivti3",
            "__umodti3",
            "__divti3",
            "__modti3",
            "__muloti4",
            "__multi3",
        ] {
            assert!(!asm.contains(libcall), "{triple} calls {libcall}");
        }

        // Execute the printed kernel on planted non-faulting inputs.
        let (got, fault) = run_printed_sqrt_kernel(&lli, ir, &a, &b, SENTINEL);
        assert_eq!(fault, (0, 0), "{triple}: non-faulting inputs faulted");
        for (lane, ((&av, &bv), &actual)) in a.iter().zip(&b).zip(&got).enumerate() {
            let expected = decimal::store(decimal::sqrt(decimal::mul(
                decimal::widen(av),
                decimal::widen(bv),
            )));
            assert!(!expected.bad, "{triple} lane {lane}");
            assert_eq!(
                expected.value as i64, planted[lane],
                "{triple} planted {lane}"
            );
            assert_eq!(actual, planted[lane], "{triple} lane {lane}");
        }

        // Execute the printed kernel with negative scale-16 and scale-8 inputs taking the fatal fault.
        let fault_program = decimal_sqrt_fault_program(&target, fault_a.len() as u64);
        let fault_printed = printer
            .print(&fault_program, &target)
            .unwrap_or_else(|e| panic!("{triple} fault: {e}"));
        let fault_ir = fault_printed.artifact.text().expect("LLVM IR text");
        let (got, fault) = run_printed_sqrt_kernel(&lli, fault_ir, &fault_a, &fault_b, SENTINEL);
        // Lane 1 is the lowest faulting lane, encoded as lane + 1 = 2.
        assert_eq!(
            fault,
            (FAULT_FATAL_ARITHMETIC, 2),
            "{triple}: negative decimal sqrt must record fatal arithmetic fault"
        );
        assert_eq!(got[0], 141_421_356, "{triple}: valid lane 0");
        assert_eq!(got[1], SENTINEL, "{triple}: faulting lane 1 must not store");
        assert_eq!(got[2], SENTINEL, "{triple}: faulting lane 2 must not store");
        assert_eq!(got[3], 3, "{triple}: valid non-scale-8 lane 3");
    }
}
