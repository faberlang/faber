use crate::SwiftCodegen;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirConversionTarget, HirExpression, HirExpressionKind, HirFunction,
    HirId, HirItem, HirItemKind, HirLiteral, HirModule, HirParam, HirParamMode, HirStoreKind,
    HirStoreSite, HirUnOp,
};
use radix_lexer::{Interner, Span};
use radix_types::{NumericWidth, Primitive, Type, TypeId, TypeTable};
use std::process::Command;

struct Builder {
    next_id: u32,
    next_def: u32,
    interner: Interner,
    types: TypeTable,
}

impl Builder {
    fn new() -> Self {
        Self {
            next_id: 1,
            next_def: 1,
            interner: Interner::new(),
            types: TypeTable::new(),
        }
    }

    fn id(&mut self) -> HirId {
        let id = HirId(self.next_id);
        self.next_id += 1;
        id
    }

    fn def(&mut self) -> DefId {
        let def = DefId(self.next_def);
        self.next_def += 1;
        def
    }

    fn sym(&mut self, s: &str) -> radix_lexer::Symbol {
        self.interner.intern(s)
    }

    fn expr(&mut self, kind: HirExpressionKind, ty: Option<TypeId>) -> HirExpression {
        HirExpression {
            id: self.id(),
            kind,
            ty,
            span: Span::default(),
        }
    }

    fn path(&mut self, def: DefId, ty: TypeId) -> HirExpression {
        self.expr(HirExpressionKind::Path(def), Some(ty))
    }

    fn lit(&mut self, value: u64, ty: TypeId) -> HirExpression {
        self.expr(HirExpressionKind::Literal(HirLiteral::Int(value)), Some(ty))
    }

    fn bin(
        &mut self,
        op: HirBinOp,
        lhs: HirExpression,
        rhs: HirExpression,
        ty: TypeId,
    ) -> HirExpression {
        self.expr(
            HirExpressionKind::Binary(op, Box::new(lhs), Box::new(rhs)),
            Some(ty),
        )
    }

    fn neg(&mut self, operand: HirExpression, ty: TypeId) -> HirExpression {
        self.expr(
            HirExpressionKind::Unary(HirUnOp::Neg, Box::new(operand)),
            Some(ty),
        )
    }

    fn abs(&mut self, receiver: HirExpression, ty: TypeId) -> HirExpression {
        let method = self.sym("abs");
        self.expr(
            HirExpressionKind::MethodCall(Box::new(receiver), method, Vec::new(), Vec::new(), None),
            Some(ty),
        )
    }

    fn implicit_return(&mut self, source: HirExpression, target: TypeId) -> HirExpression {
        self.expr(
            HirExpressionKind::Conversion {
                source: Box::new(source),
                target: HirConversionTarget::Type(target),
                recovery: None,
                params: Vec::new(),
                route: None,
                implicit: Some(HirStoreSite {
                    kind: HirStoreKind::Return,
                    slot: None,
                    inferred_from: None,
                    inferred_text: None,
                }),
            },
            Some(target),
        )
    }

    fn explicit_cast(&mut self, source: HirExpression, target: TypeId) -> HirExpression {
        self.expr(
            HirExpressionKind::Conversion {
                source: Box::new(source),
                target: HirConversionTarget::Type(target),
                recovery: None,
                params: Vec::new(),
                route: None,
                implicit: None,
            },
            Some(target),
        )
    }

    fn func(
        &mut self,
        name: &str,
        params: Vec<(DefId, &str, TypeId)>,
        ret_ty: TypeId,
        body_expr: HirExpression,
    ) -> HirItem {
        let fn_def = self.def();
        let fn_name = self.sym(name);
        let hir_params = params
            .into_iter()
            .map(|(def_id, pname, ty)| HirParam {
                def_id,
                name: self.sym(pname),
                ty,
                mode: HirParamMode::Owned,
                default: None,
                optional: false,
                sponte: false,
                span: Span::default(),
            })
            .collect();
        HirItem {
            annotations: Vec::new(),
            id: self.id(),
            def_id: fn_def,
            kind: HirItemKind::Function(Box::new(HirFunction {
                name: fn_name,
                type_params: Vec::new(),
                params: hir_params,
                cli_args: None,
                ret_ty: Some(ret_ty),
                err_ty: None,
                body: Some(HirBlock {
                    discipline: Default::default(),
                    statements: Vec::new(),
                    expr: Some(Box::new(body_expr)),
                    span: Span::default(),
                    breakable: None,
                    end: None,
                }),
                posture: radix_syntax::CallablePosture::SyncFinite,
                is_async: false,
                is_generator: false,
                is_kernel: false,
                test: None,
                field_walk_template: false,
                field_walk_instance: false,
                is_capturing: false,
                is_pure: false,
                is_readonly: false,
                is_static: false,
                is_arena: false,
            })),
            span: Span::default(),
        }
    }
}

fn compile_and_run(
    swift_module: &str,
    main_driver: &str,
) -> (std::path::PathBuf, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path();

    let runtime_dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("runtime/Sources/FaberRuntime");
    let mut rt_files = Vec::new();
    for entry in std::fs::read_dir(&runtime_dir).expect("read FaberRuntime sources") {
        let path = entry.expect("dir entry").path();
        if path.extension().is_some_and(|e| e == "swift") {
            rt_files.push(path);
        }
    }
    let mut rt_cmd = Command::new("swiftc");
    rt_cmd.args(["-swift-version", "6"]);
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    rt_cmd.args(["-target", "arm64-apple-macos15.0"]);
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    rt_cmd.args(["-target", "x86_64-apple-macos15.0"]);
    let rt_out = rt_cmd
        .args([
            "-parse-as-library",
            "-module-name",
            "FaberRuntime",
            "-emit-module",
            "-emit-module-path",
        ])
        .arg(root.join("FaberRuntime.swiftmodule"))
        .args(["-static", "-emit-library", "-o"])
        .arg(root.join("libFaberRuntime.a"))
        .args(&rt_files)
        .output()
        .expect("compile FaberRuntime");
    assert!(
        rt_out.status.success(),
        "FaberRuntime failed to compile:\n{}",
        String::from_utf8_lossy(&rt_out.stderr)
    );

    let mod_path = root.join("Chained.swift");
    let main_path = root.join("main.swift");
    std::fs::write(&mod_path, swift_module).expect("write Chained.swift");
    std::fs::write(&main_path, main_driver).expect("write main.swift");

    let binary = root.join("program");
    let mut cmd = Command::new("swiftc");
    cmd.args(["-swift-version", "6"]);
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    cmd.args(["-target", "arm64-apple-macos15.0"]);
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    cmd.args(["-target", "x86_64-apple-macos15.0"]);
    let build = cmd
        .args([&mod_path, &main_path])
        .arg("-o")
        .arg(&binary)
        .arg("-I")
        .arg(root)
        .arg("-L")
        .arg(root)
        .arg("-lFaberRuntime")
        .output()
        .expect("compile swift test program");
    assert!(
        build.status.success(),
        "Swift 6 compilation failed:\n{}\n\nModule:\n{}",
        String::from_utf8_lossy(&build.stderr),
        swift_module
    );
    (binary, dir)
}

#[test]
fn chained_int_arithmetic_lowers_wide_intermediates_via_magnus_and_matches_exact_semantics() {
    let mut b = Builder::new();
    let i64_ty = b.types.primitive(Primitive::Int);
    let bool_ty = b.types.primitive(Primitive::Bool);
    let f64_ty = b.types.primitive(Primitive::Float);
    let str_ty = b.types.primitive(Primitive::String);
    let i256_ty = b.types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(256),
    ));

    // 1. (code / 16) % 16 -> stays on fast faberX* path.
    let code = b.def();
    let p_code = b.path(code, i64_ty);
    let l16a = b.lit(16, i64_ty);
    let l16b = b.lit(16, i64_ty);
    let q = b.bin(HirBinOp::Div, p_code, l16a, i64_ty);
    let e_div_mod = b.bin(HirBinOp::Mod, q, l16b, i64_ty);
    let r_div_mod = b.implicit_return(e_div_mod, i64_ty);
    let f_div_mod = b.func(
        "div_mod_chain",
        vec![(code, "code", i64_ty)],
        i64_ty,
        r_div_mod,
    );

    // 2. idx * 10 + d -> stays on fast faberX* path.
    let idx = b.def();
    let d = b.def();
    let p_idx = b.path(idx, i64_ty);
    let l10 = b.lit(10, i64_ty);
    let mul10 = b.bin(HirBinOp::Mul, p_idx, l10, i64_ty);
    let p_d = b.path(d, i64_ty);
    let e_mul_add = b.bin(HirBinOp::Add, mul10, p_d, i64_ty);
    let r_mul_add = b.implicit_return(e_mul_add, i64_ty);
    let f_mul_add = b.func(
        "mul_add_chain",
        vec![(idx, "idx", i64_ty), (d, "d", i64_ty)],
        i64_ty,
        r_mul_add,
    );

    // 3. whole * length + (rem * length) / dim -> exceeds i128, lowers via Magnus.
    let whole = b.def();
    let length = b.def();
    let rem = b.def();
    let dim = b.def();
    let p_w = b.path(whole, i64_ty);
    let p_l1 = b.path(length, i64_ty);
    let lhs_wl = b.bin(HirBinOp::Mul, p_w, p_l1, i64_ty);
    let p_r = b.path(rem, i64_ty);
    let p_l2 = b.path(length, i64_ty);
    let rl = b.bin(HirBinOp::Mul, p_r, p_l2, i64_ty);
    let p_dim = b.path(dim, i64_ty);
    let rld = b.bin(HirBinOp::Div, rl, p_dim, i64_ty);
    let e_weighted = b.bin(HirBinOp::Add, lhs_wl, rld, i64_ty);
    let r_weighted = b.implicit_return(e_weighted, i64_ty);
    let f_weighted = b.func(
        "weighted_split",
        vec![
            (whole, "whole", i64_ty),
            (length, "length", i64_ty),
            (rem, "rem", i64_ty),
            (dim, "dim", i64_ty),
        ],
        i64_ty,
        r_weighted,
    );

    // 4. rank * (rows + cols) * 2 -> exceeds i128, lowers via Magnus.
    let rank = b.def();
    let rows = b.def();
    let cols = b.def();
    let p_rank = b.path(rank, i64_ty);
    let p_rows = b.path(rows, i64_ty);
    let p_cols = b.path(cols, i64_ty);
    let rc = b.bin(HirBinOp::Add, p_rows, p_cols, i64_ty);
    let rrc = b.bin(HirBinOp::Mul, p_rank, rc, i64_ty);
    let l2 = b.lit(2, i64_ty);
    let e_scaled = b.bin(HirBinOp::Mul, rrc, l2, i64_ty);
    let r_scaled = b.implicit_return(e_scaled, i64_ty);
    let f_scaled = b.func(
        "scaled_sum",
        vec![
            (rank, "rank", i64_ty),
            (rows, "rows", i64_ty),
            (cols, "cols", i64_ty),
        ],
        i64_ty,
        r_scaled,
    );

    // 5. ((a * b + c * d) - e * f) - g * h -> intermediate hits 2^127 (past Int128.max), cancels to 0.
    let pa = b.def();
    let pb = b.def();
    let pc = b.def();
    let pd = b.def();
    let pe = b.def();
    let pf = b.def();
    let pg = b.def();
    let ph = b.def();
    let ea = b.path(pa, i64_ty);
    let eb = b.path(pb, i64_ty);
    let ec = b.path(pc, i64_ty);
    let ed = b.path(pd, i64_ty);
    let ee = b.path(pe, i64_ty);
    let ef = b.path(pf, i64_ty);
    let eg = b.path(pg, i64_ty);
    let eh = b.path(ph, i64_ty);
    let p1 = b.bin(HirBinOp::Mul, ea, eb, i64_ty);
    let p2 = b.bin(HirBinOp::Mul, ec, ed, i64_ty);
    let p3 = b.bin(HirBinOp::Mul, ee, ef, i64_ty);
    let p4 = b.bin(HirBinOp::Mul, eg, eh, i64_ty);
    let s12 = b.bin(HirBinOp::Add, p1, p2, i256_ty);
    let s123 = b.bin(HirBinOp::Sub, s12, p3, i256_ty);
    let e_cancel = b.bin(HirBinOp::Sub, s123, p4, i64_ty);
    let r_cancel = b.implicit_return(e_cancel, i64_ty);
    let f_cancel = b.func(
        "cancel_over_i128",
        vec![
            (pa, "a", i64_ty),
            (pb, "b", i64_ty),
            (pc, "c", i64_ty),
            (pd, "d", i64_ty),
            (pe, "e", i64_ty),
            (pf, "f", i64_ty),
            (pg, "g", i64_ty),
            (ph, "h", i64_ty),
        ],
        i64_ty,
        r_cancel,
    );

    // 6. Comparison, float comparison, true division, string conversion, and -(abs(...)).
    let mk_scaled = |b: &mut Builder, ra: DefId, ro: DefId, co: DefId| {
        let p_ra = b.path(ra, i64_ty);
        let p_ro = b.path(ro, i64_ty);
        let p_co = b.path(co, i64_ty);
        let sum = b.bin(HirBinOp::Add, p_ro, p_co, i64_ty);
        let prod = b.bin(HirBinOp::Mul, p_ra, sum, i64_ty);
        let two = b.lit(2, i64_ty);
        b.bin(HirBinOp::Mul, prod, two, i256_ty)
    };

    let (r1, o1, c1) = (b.def(), b.def(), b.def());
    let sc1 = mk_scaled(&mut b, r1, o1, c1);
    let zero = b.lit(0, i64_ty);
    let cmp_gt = b.bin(HirBinOp::Gt, sc1, zero, bool_ty);
    let f_cmp_gt = b.func(
        "wide_cmp_gt",
        vec![(r1, "a", i64_ty), (o1, "b", i64_ty), (c1, "c", i64_ty)],
        bool_ty,
        cmp_gt,
    );

    let (r2, o2, c2, fv) = (b.def(), b.def(), b.def(), b.def());
    let sc2 = mk_scaled(&mut b, r2, o2, c2);
    let pf = b.path(fv, f64_ty);
    let cmp_f = b.bin(HirBinOp::Gt, sc2, pf, bool_ty);
    let f_cmp_f = b.func(
        "wide_cmp_float",
        vec![
            (r2, "a", i64_ty),
            (o2, "b", i64_ty),
            (c2, "c", i64_ty),
            (fv, "f", f64_ty),
        ],
        bool_ty,
        cmp_f,
    );

    let (r3, o3, c3) = (b.def(), b.def(), b.def());
    let sc3 = mk_scaled(&mut b, r3, o3, c3);
    let two_d = b.lit(2, i64_ty);
    let tdiv = b.bin(HirBinOp::TrueDiv, sc3, two_d, f64_ty);
    let f_tdiv = b.func(
        "wide_true_div",
        vec![(r3, "a", i64_ty), (o3, "b", i64_ty), (c3, "c", i64_ty)],
        f64_ty,
        tdiv,
    );

    let (r4, o4, c4) = (b.def(), b.def(), b.def());
    let sc4 = mk_scaled(&mut b, r4, o4, c4);
    let to_str = b.explicit_cast(sc4, str_ty);
    let f_to_str = b.func(
        "wide_to_string",
        vec![(r4, "a", i64_ty), (o4, "b", i64_ty), (c4, "c", i64_ty)],
        str_ty,
        to_str,
    );

    let (r5, o5, c5) = (b.def(), b.def(), b.def());
    let sc5 = mk_scaled(&mut b, r5, o5, c5);
    let ab = b.abs(sc5, i256_ty);
    let ng = b.neg(ab, i64_ty);
    let r_neg_abs = b.implicit_return(ng, i64_ty);
    let f_neg_abs = b.func(
        "wide_neg_abs",
        vec![(r5, "a", i64_ty), (o5, "b", i64_ty), (c5, "c", i64_ty)],
        i64_ty,
        r_neg_abs,
    );

    let hir = HirModule {
        items: vec![
            f_div_mod, f_mul_add, f_weighted, f_scaled, f_cancel, f_cmp_gt, f_cmp_f, f_tdiv,
            f_to_str, f_neg_abs,
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let mut codegen = SwiftCodegen::new(&hir, &b.types, &b.interner);
    codegen.set_output_mode(crate::OutputMode::Library, None);
    let output = codegen
        .generate(&hir, &b.types, &b.interner)
        .expect("Swift codegen must handle wide chained int arithmetic without not_yet");

    assert!(
        !output
            .code
            .contains("wide_int_width_target_unsupported_not_yet"),
        "unexpected wide_int_not_yet:\n{}",
        output.code
    );
    assert!(
        output.runtime_helpers.uses_faber_runtime && output.code.contains("import FaberRuntime"),
        "Magnus lowering must import FaberRuntime:\n{}",
        output.code
    );
    assert!(
        output.code.contains("func faberMMul(")
            && output
                .code
                .contains("func faberInfStore<T: FixedWidthInteger>("),
        "wide exact lowering must emit Magnus helpers:\n{}",
        output.code
    );
    assert!(
        output.code.contains("faberXMod(faberXDiv(")
            && output.code.contains("faberXAddWide(faberXMulWide("),
        "narrow chained ops must stay on fast faberX* path:\n{}",
        output.code
    );

    if Command::new("swiftc").arg("--version").output().is_err() {
        return;
    }

    let driver = r#"import Foundation
import FaberRuntime

let mode = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "ok"
switch mode {
case "ok":
    print(div_mod_chain(code: 0xAB))
    print(div_mod_chain(code: -1))
    print(div_mod_chain(code: -17))
    print(mul_add_chain(idx: 12, d: 3))
    print(mul_add_chain(idx: -5, d: 2))
    print(weighted_split(whole: 3, length: 10, rem: 7, dim: 4))
    print(weighted_split(whole: -3, length: 10, rem: -7, dim: 4))
    print(weighted_split(whole: Int.max, length: Int.max, rem: Int.max, dim: -1))
    print(scaled_sum(rank: 2, rows: 3, cols: 4))
    print(scaled_sum(rank: 0, rows: Int.max, cols: Int.max))
    print(cancel_over_i128(a: Int.min, b: Int.min, c: Int.min, d: Int.min, e: Int.min, f: Int.min, g: Int.min, h: Int.min))
    print(wide_cmp_gt(a: 1, b: Int.max, c: Int.max))
    print(wide_cmp_gt(a: -1, b: Int.max, c: Int.max))
    print(wide_cmp_float(a: 1, b: Int.max, c: 1, f: 18446744073709551616.0))
    print(wide_cmp_float(a: 1, b: Int.max, c: 2, f: 18446744073709551616.0))
    print(wide_true_div(a: 1, b: 5, c: 7))
    print(wide_to_string(a: 1, b: Int.max, c: Int.max))
    print(wide_neg_abs(a: -2, b: 3, c: 4))
    let two96 = faberMShl(Magnus(Int64(1)), Magnus(Int64(96)))
    let two127 = faberMShl(Magnus(Int64(1)), Magnus(Int64(127)))
    let two128 = faberMShl(Magnus(Int64(1)), Magnus(Int64(128)))
    print(faberMClamp(two96, UInt128.self) == (UInt128(1) << 96))
    print(faberMClamp(Magnus(Int64(-1)), UInt128.self) == 0)
    print(faberMWrap((two128 + two96) + Magnus(Int64(7)), UInt128.self) == ((UInt128(1) << 96) | 7))
    print(faberMClamp(-two96, Int128.self) == -(Int128(1) << 96))
    print(faberMClamp(two127, Int128.self) == Int128.max)
    print(faberMClamp(-two128, Int128.self) == Int128.min)
    print(faberMWrap(two127, Int128.self) == Int128.min)
case "overflow":
    print(weighted_split(whole: Int.min, length: Int.min, rem: Int.min, dim: 1))
case "divzero":
    print(weighted_split(whole: 1, length: 1, rem: 1, dim: 0))
case "neg_overflow":
    print(wide_neg_abs(a: 1, b: Int.max, c: 1))
default:
    exit(99)
}
"#;

    let (binary, _dir) = compile_and_run(&output.code, driver);

    let ok = Command::new(&binary).arg("ok").output().expect("run ok");
    assert!(
        ok.status.success(),
        "ok mode failed ({:?}):\nstdout:\n{}\nstderr:\n{}",
        ok.status,
        String::from_utf8_lossy(&ok.stdout),
        String::from_utf8_lossy(&ok.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&ok.stdout),
        "\
10
15
14
123
-48
47
-48
0
28
0
0
true
false
false
true
12.0
36893488147419103228
-28
true
true
true
true
true
true
true
"
    );

    let overflow = Command::new(&binary)
        .arg("overflow")
        .output()
        .expect("run overflow");
    assert_eq!(overflow.status.code(), Some(70));
    let overflow_err = String::from_utf8_lossy(&overflow.stderr);
    assert!(
        overflow_err.contains("170141183460469231731687303715884105728 does not fit in `i64`"),
        "unexpected overflow stderr: {overflow_err}"
    );

    let divzero = Command::new(&binary)
        .arg("divzero")
        .output()
        .expect("run divzero");
    assert_eq!(divzero.status.code(), Some(70));
    assert!(
        String::from_utf8_lossy(&divzero.stderr).contains("integer division failed"),
        "unexpected divzero stderr: {}",
        String::from_utf8_lossy(&divzero.stderr)
    );

    let neg_overflow = Command::new(&binary)
        .arg("neg_overflow")
        .output()
        .expect("run neg_overflow");
    assert_eq!(neg_overflow.status.code(), Some(70));
    let neg_err = String::from_utf8_lossy(&neg_overflow.stderr);
    assert!(
        neg_err.contains("-18446744073709551616 does not fit in `i64`"),
        "unexpected neg_overflow stderr: {neg_err}"
    );
}
