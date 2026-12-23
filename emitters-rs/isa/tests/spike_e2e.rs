//! End-to-end spike tests:
//! 1. Direct LIR -> AArch64 Mach-O `.o` with `__TEXT,__const` `DataObject` + `write` syscall import
//! 2. Differential parity against `radix-lir-oracle` on checked addition (normal + overflow trap)
//! 3. Live `faber emit --target isa` and `faber build --target isa` on `examples/hello_add.fab`

use faber_emit_isa::document::{
    TargetArch, compile_for_target, compile_to_aarch64, compile_to_x86_64,
};
use isa_aarch64::OptLevel;
use radix_lir::semantics::Scalar;
use radix_lir::{
    Block, BlockHint, BlockId, CallConv, Constant, DataId, DataObject, Entry, EntryKind, FuncId,
    Function, Import, ImportId, Inst, IntOvfOp, Op, Program, Sig, Term, TrapKind, Ty, ValId,
};
use radix_lir_oracle::{NoopHost, Outcome, run as oracle_run};
use std::fs;
use std::path::Path;
use std::process::Command;

const SCHEMA_1_ADD_CHECKED: &str = r#"(
  lir
  (schema 1)
  (name "add_checked")
  (entries (entry export "add_checked" fn0))
  (
    functions
    (
      fn
      fn0
      "add_checked"
      (sig (cc fast) (params ptr i64 i64) (rets i64 i32))
      (
        block
        bb0
        (params (v0 ptr) (v1 i64) (v2 i64))
        (inst (res (v3 i64) (v4 i8)) (int.ovf sadd.ovf v1 v2))
        (br v4 (bb2) (bb1 v3))
      )
      (
        block
        bb1
        (params (v5 i64))
        (inst (res (v6 i32)) (const (i32 +0)))
        (ret v5 v6)
      )
      (block bb2 (hint cold) (trap store-overflow 1))
    )
  )
)"#;

fn link_host_obj(obj_path: &Path, harness_path: &Path, bin_path: &Path) {
    let mut cmd = Command::new("cc");
    if TargetArch::host_default() == TargetArch::AArch64Darwin {
        cmd.args(["-arch", "arm64"]);
    }
    let link = cmd
        .arg(obj_path)
        .arg(harness_path)
        .arg("-o")
        .arg(bin_path)
        .output()
        .expect("cc");
    assert!(
        link.status.success(),
        "cc link failed:\n{}",
        String::from_utf8_lossy(&link.stderr)
    );
}

#[test]
fn cross_target_emits_both_macho_and_elf64_objects() {
    let (_p1, _c1, macho) = compile_to_aarch64(SCHEMA_1_ADD_CHECKED).expect("compile AArch64");
    assert_eq!(
        &macho[..4],
        &0xfeed_facfu32.to_le_bytes(),
        "Mach-O 64 magic"
    );

    let (_p2, _c2, elf) = compile_to_x86_64(SCHEMA_1_ADD_CHECKED).expect("compile x86-64");
    assert_eq!(&elf[..4], b"\x7fELF", "ELF64 magic");
}

#[test]
fn direct_macho_hello_world_and_add_via_data_reloc_and_write_import() {
    // Pure LIR program that:
    //   1. Calls libc `write(1, "Hello from direct AArch64 ISA!\n", 31)` via DataAddr + CallImport
    //   2. Computes checked `20 + 22` via `IntBinOvf::SAddOvf` and returns `42`
    let msg = b"Hello from direct AArch64 ISA!\n";
    let program = Program {
        name: "hello_write_add".to_owned(),
        data: vec![DataObject {
            id: DataId(0),
            name: "hello_msg".to_owned(),
            align: 1,
            readonly: true,
            section: None,
            bytes: msg.to_vec(),
        }],
        imports: vec![Import {
            id: ImportId(0),
            name: "write".to_owned(),
            sig: Sig {
                params: vec![Ty::I32, Ty::Ptr, Ty::I64],
                rets: vec![Ty::I64],
                cc: CallConv::PlatformC,
            },
        }],
        functions: vec![Function {
            id: FuncId(0),
            name: "hello_add".to_owned(),
            sig: Sig {
                params: vec![Ty::I64, Ty::I64],
                rets: vec![Ty::I64],
                cc: CallConv::FaberFast,
            },
            section: None,
            slots: vec![],
            blocks: vec![
                Block {
                    id: BlockId(0),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(0), Ty::I64), (ValId(1), Ty::I64)],
                    insts: vec![
                        Inst {
                            results: vec![(ValId(2), Ty::I32)],
                            op: Op::Const(Constant::I32(1)),
                        },
                        Inst {
                            results: vec![(ValId(3), Ty::Ptr)],
                            op: Op::DataAddr(DataId(0)),
                        },
                        Inst {
                            results: vec![(ValId(4), Ty::I64)],
                            op: Op::Const(Constant::I64(msg.len() as i64)),
                        },
                        Inst {
                            results: vec![(ValId(5), Ty::I64)],
                            op: Op::CallImport {
                                import: ImportId(0),
                                args: vec![ValId(2), ValId(3), ValId(4)],
                            },
                        },
                        Inst {
                            results: vec![(ValId(6), Ty::I64), (ValId(7), Ty::I8)],
                            op: Op::IntBinOvf {
                                op: IntOvfOp::SAddOvf,
                                lhs: ValId(0),
                                rhs: ValId(1),
                            },
                        },
                    ],
                    term: Term::Branch {
                        cond: ValId(7),
                        then_bb: BlockId(2),
                        then_args: vec![],
                        else_bb: BlockId(1),
                        else_args: vec![ValId(6)],
                    },
                },
                Block {
                    id: BlockId(1),
                    hint: BlockHint::Normal,
                    params: vec![(ValId(8), Ty::I64)],
                    insts: vec![],
                    term: Term::Return {
                        vals: vec![ValId(8)],
                    },
                },
                Block {
                    id: BlockId(2),
                    hint: BlockHint::Cold,
                    params: vec![],
                    insts: vec![],
                    term: Term::Trap {
                        kind: TrapKind::StoreOverflow,
                        site: 7,
                    },
                },
            ],
        }],
        entries: vec![Entry {
            name: "hello_add".to_owned(),
            func: FuncId(0),
            kind: EntryKind::Export,
        }],
    };

    let sexp = radix_lir::sexp::format_section(&program);
    let (_validated, compiled) =
        compile_for_target(&sexp, TargetArch::host_default(), OptLevel::Basic)
            .expect("compile hello_write_add");
    let obj = compiled.obj_bytes;

    let dir = tempfile::tempdir().expect("tempdir");
    let obj_path = dir.path().join("hello_write_add.o");
    let harness_path = dir.path().join("harness.c");
    let bin_path = dir.path().join("hello_write_add");
    fs::write(&obj_path, &obj).expect("write .o");
    fs::write(
        &harness_path,
        r#"#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern int64_t hello_add(int64_t a, int64_t b);
void __faber_rt_v1_trap_kind_site(void *arena, int32_t kind, uint32_t site) { (void)arena; (void)site; exit((int)(100 + kind)); }

int main(void) {
    int64_t r = hello_add(20, 22);
    printf("sum=%lld\n", (long long)r);
    return 0;
}
"#,
    )
    .expect("write harness");

    link_host_obj(&obj_path, &harness_path, &bin_path);

    let run = Command::new(&bin_path).output().expect("run binary");
    assert!(run.status.success(), "binary failed: {:?}", run.status);
    let stdout = String::from_utf8(run.stdout).expect("utf8");
    assert_eq!(stdout, "Hello from direct AArch64 ISA!\nsum=42\n");
}

#[test]
fn differential_oracle_parity_on_schema_1_add_checked_and_overflow_trap() {
    let (program, compiled) = compile_for_target(
        SCHEMA_1_ADD_CHECKED,
        TargetArch::host_default(),
        OptLevel::Basic,
    )
    .expect("compile add_checked");
    let obj = compiled.obj_bytes;
    let validated = radix_lir::validate(&program).expect("validate");

    // 1. Check oracle results on both normal and overflow inputs.
    let mut host = NoopHost;
    let oracle_ok = oracle_run(
        &validated,
        FuncId(0),
        &[Scalar::Ptr(0), Scalar::I64(20), Scalar::I64(22)],
        &mut host,
    )
    .expect("oracle ok");
    assert_eq!(
        oracle_ok,
        Outcome::Returned(vec![Scalar::I64(42), Scalar::I32(0)])
    );

    let oracle_ovf = oracle_run(
        &validated,
        FuncId(0),
        &[Scalar::Ptr(0), Scalar::I64(i64::MAX), Scalar::I64(1)],
        &mut host,
    )
    .expect("oracle ovf");
    assert_eq!(
        oracle_ovf,
        Outcome::Trapped {
            kind: TrapKind::StoreOverflow,
            site: 1,
        }
    );

    // 2. Link native Mach-O `.o` and verify identical two-return `(x0, x1)` and trap code/site.
    let dir = tempfile::tempdir().expect("tempdir");
    let obj_path = dir.path().join("add_checked.o");
    let harness_path = dir.path().join("harness.c");
    let bin_path = dir.path().join("add_checked");
    fs::write(&obj_path, &obj).expect("write .o");
    fs::write(
        &harness_path,
        r#"#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { int64_t val; int32_t err; } Pair;
extern Pair add_checked(void *arena, int64_t a, int64_t b);

void __faber_rt_v1_trap_kind_site(void *arena, int32_t kind, uint32_t site) {
    (void)arena;
    printf("TRAP:%d:%u\n", kind, site);
    exit(0);
}

int main(int argc, char **argv) {
    if (argc > 1 && argv[1][0] == 'o') {
        add_checked(NULL, INT64_MAX, 1);
        return 1;
    }
    Pair p = add_checked(NULL, 20, 22);
    printf("OK:%lld:%d\n", (long long)p.val, p.err);
    return 0;
}
"#,
    )
    .expect("write harness");

    link_host_obj(&obj_path, &harness_path, &bin_path);

    let ok_run = Command::new(&bin_path).output().expect("run ok");
    assert!(ok_run.status.success());
    assert_eq!(String::from_utf8(ok_run.stdout).unwrap(), "OK:42:0\n");

    let ovf_run = Command::new(&bin_path)
        .arg("overflow")
        .output()
        .expect("run ovf");
    assert!(ovf_run.status.success());
    assert_eq!(String::from_utf8(ovf_run.stdout).unwrap(), "TRAP:0:1\n");
}

#[test]
fn faber_cli_end_to_end_emit_and_build_hello_add() {
    let Some(home) = std::env::var_os("HOME") else {
        eprintln!("skipping live faber CLI test: HOME is not set");
        return;
    };
    let faber_bin = Path::new(&home).join(".faber/bin/faber");
    if !faber_bin.exists() {
        eprintln!(
            "skipping live faber CLI test: {} not installed",
            faber_bin.display()
        );
        return;
    }

    let dir = tempfile::tempdir().expect("tempdir");
    let example_src = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/hello_add.fab");
    let example = dir.path().join("hello_add.fab");
    fs::copy(&example_src, &example).expect("copy hello_add.fab");
    let exe_out = dir.path().join("hello_add");

    // 1. Emit canonical LIR via installed `faber` and compile directly via `faber_emit_isa::PLUGIN`.
    let lir = Command::new(&faber_bin)
        .args(["emit", "--target", "lir"])
        .arg(&example)
        .output()
        .expect("faber emit --target lir");
    assert!(
        lir.status.success(),
        "faber emit --target lir failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&lir.stdout),
        String::from_utf8_lossy(&lir.stderr),
    );
    let lir_doc = String::from_utf8(lir.stdout).expect("utf8 lir");

    let emit = faber_emitter_api::InProcessEmitter::execute(
        &faber_emit_isa::PLUGIN,
        faber_emitter_api::EmitterRequest::emit_document(&lir_doc),
    )
    .expect("in-process isa emit");
    let obj_bytes = emit.bytes;
    match TargetArch::host_default() {
        TargetArch::AArch64Darwin => {
            assert_eq!(
                &obj_bytes[..4],
                &0xfeed_facfu32.to_le_bytes(),
                "Mach-O 64 magic"
            );
        }
        TargetArch::X86_64Linux => {
            assert_eq!(&obj_bytes[..4], b"\x7fELF", "ELF64 magic");
        }
    }

    // 2. Build standalone host native executable directly via `faber_emit_isa::PLUGIN`.
    let build = faber_emitter_api::InProcessEmitter::execute(
        &faber_emit_isa::PLUGIN,
        faber_emitter_api::EmitterRequest::build_document(&lir_doc),
    )
    .expect("in-process isa build");
    fs::write(&exe_out, &build.bytes).expect("write built binary");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&exe_out, fs::Permissions::from_mode(0o755))
            .expect("chmod built binary");
    }

    // 3. Execute the native binary built from Faber -> MIR -> LIR -> Direct ISA!
    let run = Command::new(&exe_out)
        .output()
        .expect("execute built binary");
    assert!(
        run.status.success(),
        "built binary failed ({:?}):\n{}",
        run.status,
        String::from_utf8_lossy(&run.stderr)
    );
    let stdout = String::from_utf8(run.stdout).expect("utf8");
    let expected = match TargetArch::host_default() {
        TargetArch::AArch64Darwin => "Hello from direct AArch64 ISA (LIR)!\n",
        TargetArch::X86_64Linux => "Hello from direct x86-64 ISA (LIR)!\n",
    };
    assert_eq!(stdout, expected);
}

#[test]
fn sealed_ir_matches_document_byte_for_byte() {
    use faber_emitter_api::{EmitterOptions, EmitterRequest, InProcessEmitter};

    assert!(faber_emit_isa::PLUGIN.supports_sealed_ir());
    let program = radix_lir::sexp::decode_with_header(SCHEMA_1_ADD_CHECKED)
        .expect("decode fixture")
        .program;
    let fenced = format!("+++ sexp lir\n{SCHEMA_1_ADD_CHECKED}\n");

    for arch in ["aarch64-apple-darwin", "x86_64-unknown-linux-gnu"] {
        let opts = EmitterOptions {
            arch: Some(arch.to_owned()),
            ..EmitterOptions::default()
        };
        let doc_out = faber_emit_isa::PLUGIN
            .execute(EmitterRequest::emit_document(&fenced).with_options(opts.clone()))
            .expect("document emit");
        let sealed_out = faber_emit_isa::PLUGIN
            .execute(EmitterRequest::emit_sealed_ir(&program).with_options(opts))
            .expect("sealed emit");
        assert_eq!(sealed_out.bytes, doc_out.bytes, "mismatch for arch {arch}");
    }

    let bad = faber_emit_isa::PLUGIN
        .execute(EmitterRequest::emit_sealed_ir(&42u32))
        .expect_err("wrong sealed IR type must refuse");
    assert_eq!(bad.status(), 64);
}
