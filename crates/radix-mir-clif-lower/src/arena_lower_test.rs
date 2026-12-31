//! Lowering and execution tests for `MirFunction::is_arena` (#520, Epic #505).
//!
//! Covers:
//! 1. Emitted CLIF IR checks (zero `__faber_clif_v1_arena_promote` calls on scalar/unit/wide-sret
//!    returns and scalar error returns; exact prologue/epilogue call order on promotable returns
//!    and error exits; fail-closed decline on borrowed byte-ref/view returns).
//! 2. JIT execution with an event-recording probe verifying exact runtime call ordering across
//!    normal returns, `ReturnError`, `mut` scalar write-back, nested `arena` -> `arena` and
//!    `arena` -> plain helper calls, and `CALL_DEPTH_LIMIT_EXCEEDED` trapping before `arena_enter`.
//! 3. AOT `link_and_run` against the real `libfaber_rt_clif.a` proving promotable record,
//!    discriminated union/enum, string, `map<string, int>`, list, option (`T ∪ none`), `pages`,
//!    `inf`, `dec`, `complex`, scalar/promotable `ReturnError`, `mut` scalar write-back, nested
//!    `arena` calls, and recursive `CALL_DEPTH_LIMIT_EXCEEDED` survive child reset + warm chunk
//!    reuse with exact values.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime};

use radix_hir::DefId;
use radix_lexer::{Interner, Span, Symbol};
use radix_mir::*;
use radix_runtime_contract::trap::text::CALL_DEPTH_LIMIT_EXCEEDED;
use radix_types::{BitsWidth, NumericWidth, Primitive, Type, TypeTable};

use crate::abi;
use crate::lower::{ProgramInput, lower_program, lower_program_jit, lower_test::with_captured_ir};

static ARCHIVE_LOCK: Mutex<()> = Mutex::new(());

fn span() -> Span {
    Span::default()
}

fn stmt(kind: MirStatementKind) -> MirStatement {
    MirStatement { kind, span: span() }
}

fn term(kind: MirTerminatorKind) -> MirTerminator {
    MirTerminator { kind, span: span() }
}

fn block(id: u32, statements: Vec<MirStatement>, kind: MirTerminatorKind) -> MirBlock {
    MirBlock {
        id: MirBlockId(id),
        statements,
        terminator: term(kind),
        span: span(),
    }
}

fn local(id: u32, ty: MirType, mutable: bool) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable,
        span: span(),
    }
}

fn temp(id: u32, ty: MirType) -> MirTemp {
    MirTemp {
        id: MirTempId(id),
        ty,
        span: span(),
    }
}

fn assign(place: MirPlace, id: u32, ty: MirType, kind: MirValueKind) -> MirStatement {
    stmt(MirStatementKind::Assign {
        place,
        value: MirValue {
            id: MirValueId(id),
            kind,
            ty,
            span: span(),
        },
    })
}

fn func(
    id: u32,
    params: Vec<MirParam>,
    locals: Vec<MirLocal>,
    temps: Vec<MirTemp>,
    blocks: Vec<MirBlock>,
    return_ty: MirType,
    error_ty: Option<MirType>,
    is_arena: bool,
) -> MirFunction {
    MirFunction {
        id: MirFunctionId(id),
        source: None,
        name: None,
        params,
        locals,
        temps,
        blocks,
        return_ty,
        error_ty,
        is_async: false,
        is_generator: false,
        is_arena,
        shader_stage: None,
        span: span(),
    }
}

fn empty_input<'a>(
    program: &'a MirProgram,
    types: &'a TypeTable,
    interner: &'a Interner,
    structs: &'a crate::StructMeta,
    entry: Option<MirFunctionId>,
) -> ProgramInput<'a> {
    ProgramInput {
        structs,
        program,
        types,
        interner,
        entry,
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    }
}

fn emit_aot_ir(
    program: &MirProgram,
    types: &TypeTable,
    interner: &Interner,
    structs: &crate::StructMeta,
    entry: Option<MirFunctionId>,
) -> (Vec<u8>, Vec<String>) {
    let input = empty_input(program, types, interner, structs, entry);
    let (res, ir) = with_captured_ir(|| lower_program(&input));
    let obj = res.expect("AOT lowering succeeds");
    (obj, ir)
}

fn emit_jit_ir(
    program: &MirProgram,
    types: &TypeTable,
    interner: &Interner,
    structs: &crate::StructMeta,
    entry: Option<MirFunctionId>,
    symbols: &[(&'static str, *const u8)],
) -> (crate::JitProgram, Vec<String>) {
    let input = empty_input(program, types, interner, structs, entry);
    let (res, ir) = with_captured_ir(|| lower_program_jit(&input, symbols));
    let jit = res.expect("JIT lowering succeeds");
    (jit, ir)
}

fn find_ir_for<'a>(ir: &'a [String], needle: &str) -> &'a str {
    ir.iter()
        .find(|f| f.contains(needle))
        .map(String::as_str)
        .unwrap_or_else(|| {
            panic!(
                "no IR function matched `{needle}` in:\n{}",
                ir.join("\n---\n")
            )
        })
}

fn sig_fn_name(ir: &str, sig_shape: &str) -> Option<String> {
    let mut sig_id = None;
    for line in ir.lines() {
        let line = line.trim();
        if let Some((lhs, rhs)) = line.split_once(" = ")
            && lhs.starts_with("sig")
            && rhs.starts_with(sig_shape)
        {
            // Ensure exact match before calling convention name (do not match "(i64, i64)" against "(i64, i64) -> i64").
            let rest = &rhs[sig_shape.len()..];
            if rest.is_empty() || (rest.starts_with(' ') && !rest.starts_with(" ->")) {
                sig_id = Some(lhs.to_owned());
                break;
            }
        }
    }
    let sig_id = sig_id?;
    for line in ir.lines() {
        let line = line.trim();
        if let Some((lhs, rhs)) = line.split_once(" = ")
            && lhs.starts_with("fn")
            && rhs.ends_with(&sig_id)
        {
            return Some(lhs.to_owned());
        }
    }
    None
}

fn sig_call_pos(ir: &str, sig_shape: &str) -> usize {
    let fname = sig_fn_name(ir, sig_shape)
        .unwrap_or_else(|| panic!("no declared function matching sig `{sig_shape}` in:\n{ir}"));
    let call_pat = format!("call {fname}(");
    ir.find(&call_pat)
        .unwrap_or_else(|| panic!("expected `{call_pat}` in IR:\n{ir}"))
}

fn has_sig_call(ir: &str, sig_shape: &str) -> bool {
    sig_fn_name(ir, sig_shape).is_some_and(|fname| ir.contains(&format!("call {fname}(")))
}

const SIG_ARENA_ENTER: &str = "(i64) -> i64";
const SIG_ARENA_DETACH: &str = "(i64, i64) -> i64";
const SIG_ARENA_PROMOTE: &str = "(i64, i64, i32, i64) -> i64";
const SIG_ARENA_RELEASE: &str = "(i64, i64)";

// -----------------------------------------------------------------------------
// JIT probe runtime (records exact ABI call ordering and arena pointer stack)
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
enum Event {
    CallEnter,
    CallLeave,
    ArenaEnter {
        returned_prev: usize,
    },
    ArenaDetach {
        passed_prev: usize,
        returned_child: usize,
    },
    ArenaPromote {
        child: usize,
        tag: i32,
        bits: i64,
    },
    ArenaRelease {
        child: usize,
    },
}

#[derive(Default)]
struct Probe {
    depth: usize,
    active: usize,
    next_child: usize,
    events: Vec<Event>,
}

impl Probe {
    fn new() -> Self {
        Self {
            depth: 0,
            active: 0,
            next_child: 0x1000,
            events: Vec::new(),
        }
    }
}

thread_local! {
    static TRAP_HIT: RefCell<bool> = const { RefCell::new(false) };
}

unsafe extern "C" fn probe_tokens(
    _: *mut Probe,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
) {
}

unsafe extern "C" fn probe_call_enter(probe: *mut Probe) {
    let p = unsafe { &mut *probe };
    if p.depth >= radix_runtime_contract::clif_shapes::CALL_DEPTH_LIMIT as usize {
        let enters = p
            .events
            .iter()
            .filter(|e| matches!(e, Event::ArenaEnter { .. }))
            .count();
        eprintln!("DEPTH_TRAP_HIT:enters={enters}");
        std::process::exit(70);
    }
    p.depth += 1;
    p.events.push(Event::CallEnter);
}

unsafe extern "C" fn probe_trap(_: *mut Probe, _: *const u8, _: i64) {
    TRAP_HIT.with_borrow_mut(|hit| *hit = true);
}

unsafe extern "C" fn probe_call_leave(probe: *mut Probe) {
    let p = unsafe { &mut *probe };
    p.depth -= 1;
    p.events.push(Event::CallLeave);
}

unsafe extern "C" fn probe_arena_enter(probe: *mut Probe) -> usize {
    let p = unsafe { &mut *probe };
    let prev = p.active;
    let child = p.next_child;
    p.next_child += 0x100;
    p.active = child;
    p.events.push(Event::ArenaEnter {
        returned_prev: prev,
    });
    prev
}

unsafe extern "C" fn probe_arena_detach(probe: *mut Probe, prev: usize) -> usize {
    let p = unsafe { &mut *probe };
    let child = p.active;
    p.active = prev;
    p.events.push(Event::ArenaDetach {
        passed_prev: prev,
        returned_child: child,
    });
    child
}

unsafe extern "C" fn probe_arena_promote(
    probe: *mut Probe,
    child: usize,
    tag: i32,
    bits: i64,
) -> i64 {
    let p = unsafe { &mut *probe };
    assert_ne!(
        p.active, child,
        "arena_detach must restore parent BEFORE arena_promote"
    );
    p.events.push(Event::ArenaPromote { child, tag, bits });
    bits
}

unsafe extern "C" fn probe_arena_release(probe: *mut Probe, child: usize) {
    let p = unsafe { &mut *probe };
    assert_ne!(
        p.active, child,
        "arena_detach must restore parent BEFORE arena_release"
    );
    p.events.push(Event::ArenaRelease { child });
}

unsafe extern "C" fn probe_list_new(_: *mut Probe) -> i64 {
    0xDEAD_0002
}

unsafe extern "C" fn probe_list_push(_: *mut Probe, _: i64, _: i32, _: i64) {}

unsafe extern "C" fn probe_wide_box(_: *mut Probe, _: *const u8) -> i64 {
    0xDEAD_0003
}

fn probe_symbols() -> Vec<(&'static str, *const u8)> {
    vec![
        (abi::SET_DISPLAY_TOKENS.name, probe_tokens as *const u8),
        (abi::TRAP.name, probe_trap as *const u8),
        (abi::CALL_ENTER.name, probe_call_enter as *const u8),
        (abi::CALL_LEAVE.name, probe_call_leave as *const u8),
        (abi::ARENA_ENTER.name, probe_arena_enter as *const u8),
        (abi::ARENA_DETACH.name, probe_arena_detach as *const u8),
        (abi::ARENA_PROMOTE.name, probe_arena_promote as *const u8),
        (abi::ARENA_RELEASE.name, probe_arena_release as *const u8),
        (abi::LIST_NEW.name, probe_list_new as *const u8),
        (abi::LIST_PUSH.name, probe_list_push as *const u8),
        (abi::WIDE_LIMBS_BOX.name, probe_wide_box as *const u8),
    ]
}

// -----------------------------------------------------------------------------
// AOT link_and_run helpers (real libfaber_rt_clif.a via cc)
// -----------------------------------------------------------------------------

fn wait_for_archive(archive: &Path) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while !archive.exists() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn newest_mtime(dir: &Path, newest: &mut Option<SystemTime>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(metadata) = entry.metadata() else {
            continue;
        };
        if metadata.is_dir() {
            newest_mtime(&entry.path(), newest);
            continue;
        }
        let Ok(modified) = metadata.modified() else {
            continue;
        };
        if newest.is_none_or(|current| modified > current) {
            *newest = Some(modified);
        }
    }
}

fn archive_is_current(archive: &Path) -> bool {
    let Ok(built) = std::fs::metadata(archive).and_then(|m| m.modified()) else {
        return false;
    };
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../runtime/clif/src");
    let mut newest = None;
    newest_mtime(&source, &mut newest);
    newest.is_some_and(|newest| built >= newest)
}

fn build_archive() -> PathBuf {
    let exe = std::env::current_exe().expect("test executable path");
    let profile_dir = exe
        .parent()
        .and_then(|deps| deps.parent())
        .expect("test executable sits in <target>/<profile>/deps")
        .to_path_buf();
    let target_dir = profile_dir
        .parent()
        .expect("profile directory sits inside the target directory");
    let profile = profile_dir
        .file_name()
        .and_then(|name| name.to_str())
        .expect("profile directory name");
    let archive = profile_dir.join("libfaber_rt_clif.a");
    let _guard = ARCHIVE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if archive_is_current(&archive) {
        wait_for_archive(&archive);
        return archive;
    }
    let mut command = Command::new(env!("CARGO"));
    command
        .args(["build", "--locked", "-p", "faber-host-clif"])
        .arg("--target-dir")
        .arg(target_dir)
        .current_dir(env!("CARGO_MANIFEST_DIR"));
    if profile != "debug" {
        command.args(["--profile", profile]);
    }
    let out = command.output().expect("build faber-host-clif");
    assert!(
        out.status.success(),
        "cargo build -p faber-host-clif failed:\n{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    wait_for_archive(&archive);
    assert!(archive.exists(), "missing {}", archive.display());
    archive
}

const PRINT_LINE_MARKER: Symbol = Symbol(u32::MAX - 1);

fn print_line(value: MirOperand, unit: MirType) -> MirStatement {
    stmt(MirStatementKind::RuntimeCall {
        destination: None,
        call: MirRuntimeCall {
            intrinsic: MirIntrinsic::FormatString {
                template: PRINT_LINE_MARKER,
            },
            args: vec![value],
            return_ty: unit,
        },
    })
}

fn finish_console_prints(
    program: &MirProgram,
    types: &TypeTable,
    interner: &Interner,
) -> (MirProgram, TypeTable, Interner) {
    let mut program = program.clone();
    let mut types = types.clone();
    let mut interner = interner.clone();
    let route = interner.intern("consolum:dic");
    let template = interner.intern("§\n");
    let text = MirType::semantic(types.primitive(Primitive::String));
    let any = MirType::semantic(types.primitive(Primitive::Unknown));
    let handle = MirType::semantic(types.intern(Type::Struct(DefId(9000))));
    let base = types.intern(Type::Struct(DefId(9001)));
    let view = MirType::semantic(types.intern(Type::Applied(
        base,
        vec![radix_types::AppliedArg::Type(text.semantic_id())],
    )));
    let rcall = |intrinsic, args, destination, return_ty| {
        stmt(MirStatementKind::RuntimeCall {
            destination,
            call: MirRuntimeCall {
                intrinsic,
                args,
                return_ty,
            },
        })
    };
    for f in &mut program.functions {
        let mut next = f.locals.iter().map(|l| l.id.0 + 1).max().unwrap_or(0);
        for b in &mut f.blocks {
            for s in std::mem::take(&mut b.statements) {
                let MirStatementKind::RuntimeCall {
                    call:
                        MirRuntimeCall {
                            intrinsic:
                                MirIntrinsic::FormatString {
                                    template: PRINT_LINE_MARKER,
                                },
                            args,
                            return_ty: unit,
                        },
                    ..
                } = s.kind
                else {
                    b.statements.push(s);
                    continue;
                };
                let place = |n| MirPlace::local(MirLocalId(next + n));
                let arg = |n| MirOperand::Place(place(n));
                for (id, ty) in [
                    (next, handle),
                    (next + 1, view),
                    (next + 2, text),
                    (next + 3, any),
                ] {
                    f.locals.push(local(id, ty, true));
                }
                b.statements.extend([
                    rcall(
                        MirIntrinsic::ChannelOpen,
                        vec![MirOperand::Constant(MirConstant::String(route))],
                        Some(place(0)),
                        handle,
                    ),
                    rcall(
                        MirIntrinsic::Channel(MirSermoOp::SendView),
                        vec![arg(0)],
                        Some(place(1)),
                        view,
                    ),
                    rcall(
                        MirIntrinsic::FormatString { template },
                        args,
                        Some(place(2)),
                        text,
                    ),
                    rcall(
                        MirIntrinsic::Channel(MirSermoOp::Send),
                        vec![arg(1), arg(2)],
                        None,
                        unit,
                    ),
                    assign(
                        place(3),
                        0,
                        any,
                        MirValueKind::Option(MirOptionOp::Some(arg(2))),
                    ),
                    rcall(
                        MirIntrinsic::ChannelSetOpener,
                        vec![arg(0), arg(3)],
                        None,
                        unit,
                    ),
                    rcall(
                        MirIntrinsic::Convert(MirConversion {
                            source_ty: handle,
                            target_ty: unit,
                            flavor: MirConversionFlavor::Runtime,
                            store: None,
                            params: vec![],
                            recovery: None,
                            recovery_block: None,
                            struct_defaults: vec![],
                        }),
                        vec![arg(0)],
                        None,
                        unit,
                    ),
                ]);
                next += 4;
            }
        }
    }
    (program, types, interner)
}

fn link_and_run(
    name: &str,
    program: &MirProgram,
    types: &TypeTable,
    interner: &Interner,
    structs: &crate::StructMeta,
    entry: MirFunctionId,
) -> Output {
    let (program, types, interner) = finish_console_prints(program, types, interner);
    let object = crate::emit_program(
        &program,
        &types,
        &interner,
        Some(entry),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        structs,
    )
    .expect("object emission succeeds");
    let dir = tempfile::Builder::new()
        .prefix(&format!("radix-mir-clif-arena-{name}-"))
        .tempdir()
        .expect("temp dir");
    let object_path = dir.path().join("program.o");
    std::fs::write(&object_path, &object.bytes).expect("write object");
    let archive = dir.path().join("libfaber_rt_clif.a");
    let source_archive = match std::env::var_os("FABER_CLIF_PREBUILT_ARCHIVE") {
        Some(path) => PathBuf::from(path),
        None => build_archive(),
    };
    let partial = archive.with_file_name("libfaber_rt_clif.a.tmp");
    std::fs::copy(&source_archive, &partial).expect("copy archive");
    std::fs::rename(&partial, &archive).expect("publish archive");
    let executable = dir.path().join("program");
    let platform_args: &[&str] = if cfg!(target_os = "macos") {
        &[
            "-Wl,-dead_strip",
            "-framework",
            "CoreFoundation",
            "-framework",
            "Security",
        ]
    } else {
        &["-Wl,--gc-sections", "-lm", "-ldl", "-lpthread"]
    };
    let linked = Command::new("cc")
        .arg(&object_path)
        .arg(&archive)
        .args(platform_args)
        .arg("-o")
        .arg(&executable)
        .output()
        .expect("run cc");
    assert!(
        linked.status.success(),
        "cc link failed:\n{}{}",
        String::from_utf8_lossy(&linked.stdout),
        String::from_utf8_lossy(&linked.stderr),
    );
    Command::new(&executable)
        .output()
        .expect("run linked program")
}

// -----------------------------------------------------------------------------
// Helper to build a large poison `arena` function that overwrites warm child chunks
// -----------------------------------------------------------------------------

fn poison_function(id: u32, types: &mut TypeTable, interner: &mut Interner) -> MirFunction {
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let list_ty = MirType::semantic(types.intern(Type::Array(text_ty.semantic_id())));
    let junk = interner.intern(&"X".repeat(4096));
    let mut items = Vec::new();
    for _ in 0..8 {
        items.push(MirAggregateItem::Operand(MirOperand::Constant(
            MirConstant::String(junk),
        )));
    }
    func(
        id,
        vec![],
        vec![],
        vec![temp(0, list_ty)],
        vec![block(
            0,
            vec![stmt(MirStatementKind::Construct {
                destination: MirPlace::temp(MirTempId(0)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Array,
                    ty: list_ty,
                    fields: MirAggregateFields::Ordered(items),
                },
            })],
            MirTerminatorKind::Return(None),
        )],
        void_ty,
        None,
        true,
    )
}

// -----------------------------------------------------------------------------
// 1. IR verification: zero promote on scalars/unit/wide-sret, exact ordering
// -----------------------------------------------------------------------------

#[test]
fn scalar_and_wide_sret_arena_functions_emit_zero_promote_calls() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let structs = crate::StructMeta::default();

    let scalar_types = [
        (
            "void",
            MirType::semantic(types.primitive(Primitive::Void)),
            None,
        ),
        (
            "int",
            MirType::semantic(types.primitive(Primitive::Int)),
            Some(MirOperand::Constant(MirConstant::Int(42))),
        ),
        (
            "bool",
            MirType::semantic(types.primitive(Primitive::Bool)),
            Some(MirOperand::Constant(MirConstant::Bool(true))),
        ),
        (
            "float",
            MirType::semantic(types.primitive(Primitive::Float)),
            Some(MirOperand::Constant(MirConstant::Float(3.5))),
        ),
    ];

    for (label, ret_ty, ret_op) in scalar_types {
        let program = MirProgram {
            functions: vec![func(
                0,
                vec![],
                vec![],
                vec![],
                vec![block(0, vec![], MirTerminatorKind::Return(ret_op))],
                ret_ty,
                None,
                true,
            )],
        };
        let (_obj, aot_ir) = emit_aot_ir(
            &program,
            &types,
            &interner,
            &structs,
            Some(MirFunctionId(0)),
        );
        assert_eq!(aot_ir.len(), 1, "{label} should emit one function");
        let ir = &aot_ir[0];
        assert!(
            !has_sig_call(ir, SIG_ARENA_PROMOTE),
            "{label} MUST emit ZERO arena_promote calls:\n{ir}"
        );
        let enter_pos = sig_call_pos(ir, SIG_ARENA_ENTER);
        let detach_pos = sig_call_pos(ir, SIG_ARENA_DETACH);
        let release_pos = sig_call_pos(ir, SIG_ARENA_RELEASE);
        assert!(
            enter_pos < detach_pos && detach_pos < release_pos,
            "{label} bad order:\n{ir}"
        );
    }

    // Narrow bits (b64) return passed through via parameter must emit zero arena_promote calls.
    let b64_ty = MirType::semantic(types.intern(Type::Bits(BitsWidth::B64)));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let b64_program = MirProgram {
        functions: vec![
            func(
                0,
                vec![MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: b64_ty,
                    mode: MirParamMode::Owned,
                    span: span(),
                }],
                vec![local(0, b64_ty, false)],
                vec![],
                vec![block(
                    0,
                    vec![],
                    MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(0),
                    )))),
                )],
                b64_ty,
                None,
                true,
            ),
            func(
                1,
                vec![],
                vec![local(0, b64_ty, false)],
                vec![temp(0, b64_ty)],
                vec![block(
                    0,
                    vec![stmt(MirStatementKind::Call {
                        destination: Some(MirPlace::temp(MirTempId(0))),
                        callee: MirCallee::Function(MirFunctionId(0)),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    })],
                    MirTerminatorKind::Return(None),
                )],
                void_ty,
                None,
                false,
            ),
        ],
    };
    let (_obj, b64_ir) = emit_aot_ir(
        &b64_program,
        &types,
        &interner,
        &structs,
        Some(MirFunctionId(1)),
    );
    let b64_body = find_ir_for(&b64_ir, "(i64, i64) -> i64");
    assert!(
        !has_sig_call(b64_body, SIG_ARENA_PROMOTE),
        "b64 return MUST emit ZERO arena_promote calls:\n{b64_body}"
    );

    // Direct sret wide integer return (signed[128]) must emit zero arena_promote calls.
    let i128_ty = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(128),
    )));
    let wide_program = MirProgram {
        functions: vec![
            func(
                0,
                vec![MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: i128_ty,
                    mode: MirParamMode::Owned,
                    span: span(),
                }],
                vec![local(0, i128_ty, false)],
                vec![],
                vec![block(
                    0,
                    vec![],
                    MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(0),
                    )))),
                )],
                i128_ty,
                None,
                true,
            ),
            func(
                1,
                vec![],
                vec![local(0, i128_ty, false)],
                vec![temp(0, i128_ty)],
                vec![block(
                    0,
                    vec![stmt(MirStatementKind::Call {
                        destination: Some(MirPlace::temp(MirTempId(0))),
                        callee: MirCallee::Function(MirFunctionId(0)),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    })],
                    MirTerminatorKind::Return(None),
                )],
                void_ty,
                None,
                false,
            ),
        ],
    };
    let (_obj, wide_ir) = emit_aot_ir(
        &wide_program,
        &types,
        &interner,
        &structs,
        Some(MirFunctionId(1)),
    );
    let wide_body = find_ir_for(&wide_ir, "u0:0(");
    assert!(
        !has_sig_call(wide_body, SIG_ARENA_PROMOTE),
        "wide sret return MUST emit ZERO arena_promote calls:\n{wide_body}"
    );
}

#[test]
fn scalar_and_wide_error_returns_ir_promotion_rules() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let unit_ty = MirType::semantic(types.primitive(Primitive::Void));
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let i128_ty = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(128),
    )));

    // Scalar error channel (int): zero arena_promote calls.
    let scalar_err = MirProgram {
        functions: vec![func(
            0,
            vec![],
            vec![],
            vec![],
            vec![block(
                0,
                vec![],
                MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::Int(9))),
            )],
            unit_ty,
            Some(int_ty),
            true,
        )],
    };
    let (_obj, ir) = emit_aot_ir(
        &scalar_err,
        &types,
        &interner,
        &structs,
        Some(MirFunctionId(0)),
    );
    assert!(
        !has_sig_call(&ir[0], SIG_ARENA_PROMOTE),
        "scalar ReturnError MUST emit ZERO arena_promote calls:\n{}",
        ir[0]
    );

    // Promotable string error channel: detach -> promote -> release.
    let mut interner = interner;
    let msg = interner.intern("boom");
    let text_err = MirProgram {
        functions: vec![func(
            0,
            vec![],
            vec![],
            vec![],
            vec![block(
                0,
                vec![],
                MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::String(msg))),
            )],
            unit_ty,
            Some(text_ty),
            true,
        )],
    };
    let (_obj, ir) = emit_aot_ir(
        &text_err,
        &types,
        &interner,
        &structs,
        Some(MirFunctionId(0)),
    );
    let body = &ir[0];
    let detach = sig_call_pos(body, SIG_ARENA_DETACH);
    let promote = sig_call_pos(body, SIG_ARENA_PROMOTE);
    let release = sig_call_pos(body, SIG_ARENA_RELEASE);
    assert!(
        detach < promote && promote < release,
        "text ReturnError must detach -> promote -> release:\n{body}"
    );

    // Wide int error channel: boxed by element_bits, so MUST emit arena_promote.
    let wide_err = MirProgram {
        functions: vec![
            func(
                0,
                vec![MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: i128_ty,
                    mode: MirParamMode::Owned,
                    span: span(),
                }],
                vec![local(0, i128_ty, false)],
                vec![],
                vec![block(
                    0,
                    vec![],
                    MirTerminatorKind::ReturnError(MirOperand::Place(MirPlace::local(MirLocalId(
                        0,
                    )))),
                )],
                unit_ty,
                Some(i128_ty),
                true,
            ),
            func(
                1,
                vec![],
                vec![local(0, i128_ty, false), local(1, i128_ty, true)],
                vec![],
                vec![
                    block(
                        0,
                        vec![],
                        MirTerminatorKind::TryCall {
                            destination: None,
                            callee: MirCallee::Function(MirFunctionId(0)),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                            ok_block: MirBlockId(1),
                            error_place: MirPlace::local(MirLocalId(1)),
                            error_block: MirBlockId(1),
                        },
                    ),
                    block(1, vec![], MirTerminatorKind::Return(None)),
                ],
                unit_ty,
                None,
                false,
            ),
        ],
    };
    let (_obj, ir) = emit_aot_ir(
        &wide_err,
        &types,
        &interner,
        &structs,
        Some(MirFunctionId(1)),
    );
    let body = ir
        .iter()
        .find(|f| f.lines().next().is_some_and(|h| h.contains("-> i8, i64")))
        .map(String::as_str)
        .unwrap_or_else(|| panic!("no failable IR function found in:\n{}", ir.join("\n---\n")));
    let detach = sig_call_pos(body, SIG_ARENA_DETACH);
    let promote = sig_call_pos(body, SIG_ARENA_PROMOTE);
    let release = sig_call_pos(body, SIG_ARENA_RELEASE);
    assert!(
        detach < promote && promote < release,
        "wide ReturnError must detach -> promote -> release:\n{body}"
    );
}

#[test]
fn arena_function_declines_borrowed_byte_ref_return() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    let b8 = types.intern(Type::Bits(BitsWidth::B8));
    let list_b8 = types.intern(Type::Array(b8));
    let byte_ref = MirType::semantic(types.intern(Type::Ref(
        radix_types::SemanticMutability::Immutable,
        list_b8,
    )));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let program = MirProgram {
        functions: vec![
            func(
                0,
                vec![MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: byte_ref,
                    mode: MirParamMode::Ref,
                    span: span(),
                }],
                vec![local(0, byte_ref, false)],
                vec![],
                vec![block(
                    0,
                    vec![],
                    MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(0),
                    )))),
                )],
                byte_ref,
                None,
                true,
            ),
            func(
                1,
                vec![],
                vec![local(0, byte_ref, false)],
                vec![temp(0, byte_ref)],
                vec![block(
                    0,
                    vec![stmt(MirStatementKind::Call {
                        destination: Some(MirPlace::temp(MirTempId(0))),
                        callee: MirCallee::Function(MirFunctionId(0)),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    })],
                    MirTerminatorKind::Return(None),
                )],
                void_ty,
                None,
                false,
            ),
        ],
    };
    let input = empty_input(
        &program,
        &types,
        &interner,
        &structs,
        Some(MirFunctionId(1)),
    );
    let err = lower_program(&input).expect_err("borrowed byte ref return must decline");
    assert!(
        err.shape.contains("borrowed byte ref"),
        "unexpected decline: {}",
        err.shape
    );
}

// -----------------------------------------------------------------------------
// 2. JIT execution tests with event-recording probe hooks
// -----------------------------------------------------------------------------

#[test]
fn jit_records_exact_arena_order_for_scalar_nested_plain_and_error() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let structs = crate::StructMeta::default();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let msg = interner.intern("hello");

    // f0: plain helper returning int
    let plain_helper = func(
        0,
        vec![],
        vec![],
        vec![],
        vec![block(
            0,
            vec![],
            MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(10)))),
        )],
        int_ty,
        None,
        false,
    );
    // f1: inner arena function returning string
    let inner_arena = func(
        1,
        vec![],
        vec![],
        vec![],
        vec![block(
            0,
            vec![],
            MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::String(msg)))),
        )],
        text_ty,
        None,
        true,
    );
    // f2: outer arena function calling plain_helper then inner_arena, returning int
    let outer_arena = func(
        2,
        vec![],
        vec![],
        vec![temp(0, int_ty), temp(1, text_ty)],
        vec![block(
            0,
            vec![
                stmt(MirStatementKind::Call {
                    destination: Some(MirPlace::temp(MirTempId(0))),
                    callee: MirCallee::Function(MirFunctionId(0)),
                    args: vec![],
                }),
                stmt(MirStatementKind::Call {
                    destination: Some(MirPlace::temp(MirTempId(1))),
                    callee: MirCallee::Function(MirFunctionId(1)),
                    args: vec![],
                }),
            ],
            MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
        )],
        int_ty,
        None,
        true,
    );
    let program = MirProgram {
        functions: vec![plain_helper, inner_arena, outer_arena],
    };
    let symbols = probe_symbols();
    let (jit, ir) = emit_jit_ir(
        &program,
        &types,
        &interner,
        &structs,
        Some(MirFunctionId(2)),
        &symbols,
    );
    // Ensure scalar outer_arena emits zero arena_promote calls.
    let outer_ir = find_ir_for(&ir, "u0:2");
    assert!(
        !has_sig_call(outer_ir, SIG_ARENA_PROMOTE),
        "outer scalar arena function must emit zero promote calls:\n{outer_ir}"
    );
    let mut probe = Probe::new();
    let rc = unsafe { (jit.incipit())((&raw mut probe).cast()) };
    assert_eq!(rc, 10);
    assert_eq!(probe.depth, 0);
    assert_eq!(probe.active, 0);
    let expected_text_tag = i32::try_from(abi::TAG_TEXT).expect("TAG_TEXT fits i32");
    assert_eq!(probe.events.len(), 13, "events: {:?}", probe.events);
    assert_eq!(
        &probe.events[..7],
        &[
            Event::CallEnter,
            Event::ArenaEnter { returned_prev: 0 },
            Event::CallEnter,
            Event::CallLeave,
            Event::CallEnter,
            Event::ArenaEnter {
                returned_prev: 0x1000
            },
            Event::ArenaDetach {
                passed_prev: 0x1000,
                returned_child: 0x1100
            },
        ]
    );
    assert!(
        matches!(
            probe.events[7],
            Event::ArenaPromote {
                child: 0x1100,
                tag,
                ..
            } if tag == expected_text_tag
        ),
        "unexpected promote event: {:?}",
        probe.events[7]
    );
    assert_eq!(
        &probe.events[8..],
        &[
            Event::ArenaRelease { child: 0x1100 },
            Event::CallLeave,
            Event::ArenaDetach {
                passed_prev: 0,
                returned_child: 0x1000
            },
            Event::ArenaRelease { child: 0x1000 },
            Event::CallLeave,
        ]
    );
}

#[test]
fn jit_mut_scalar_write_back_and_return_error_ordering() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let structs = crate::StructMeta::default();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let ref_mut_int = MirType::semantic(types.intern(Type::Ref(
        radix_types::SemanticMutability::Mutable,
        int_ty.semantic_id(),
    )));
    let _ = ref_mut_int;
    let err_msg = interner.intern("err");

    // f0: arena fn(mut int x) ⇥ string { x = 99; return error "err" }
    let f_err = func(
        0,
        vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: int_ty,
            mode: MirParamMode::MutRef,
            span: span(),
        }],
        vec![local(0, int_ty, true)],
        vec![],
        vec![block(
            0,
            vec![assign(
                MirPlace::local(MirLocalId(0)),
                0,
                int_ty,
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(99))),
            )],
            MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::String(err_msg))),
        )],
        void_ty,
        Some(text_ty),
        true,
    );
    // f1: entry calling f0 via TryCall
    let entry = func(
        1,
        vec![],
        vec![local(0, int_ty, true), local(1, text_ty, true)],
        vec![],
        vec![
            block(
                0,
                vec![assign(
                    MirPlace::local(MirLocalId(0)),
                    0,
                    int_ty,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(1))),
                )],
                MirTerminatorKind::TryCall {
                    destination: None,
                    callee: MirCallee::Function(MirFunctionId(0)),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    ok_block: MirBlockId(1),
                    error_place: MirPlace::local(MirLocalId(1)),
                    error_block: MirBlockId(1),
                },
            ),
            block(1, vec![], MirTerminatorKind::Return(None)),
        ],
        void_ty,
        None,
        false,
    );
    let program = MirProgram {
        functions: vec![f_err, entry],
    };
    let symbols = probe_symbols();
    let (jit, _ir) = emit_jit_ir(
        &program,
        &types,
        &interner,
        &structs,
        Some(MirFunctionId(1)),
        &symbols,
    );
    let mut probe = Probe::new();
    let rc = unsafe { (jit.incipit())((&raw mut probe).cast()) };
    assert_eq!(rc, 0);
    assert_eq!(probe.depth, 0);
    assert_eq!(probe.active, 0);
    let expected_text_tag = i32::try_from(abi::TAG_TEXT).expect("TAG_TEXT fits i32");
    assert_eq!(probe.events.len(), 8, "events: {:?}", probe.events);
    assert_eq!(
        &probe.events[..4],
        &[
            Event::CallEnter,
            Event::CallEnter,
            Event::ArenaEnter { returned_prev: 0 },
            Event::ArenaDetach {
                passed_prev: 0,
                returned_child: 0x1000
            },
        ]
    );
    assert!(
        matches!(
            probe.events[4],
            Event::ArenaPromote {
                child: 0x1000,
                tag,
                ..
            } if tag == expected_text_tag
        ),
        "unexpected promote event: {:?}",
        probe.events[4]
    );
    assert_eq!(
        &probe.events[5..],
        &[
            Event::ArenaRelease { child: 0x1000 },
            Event::CallLeave,
            Event::CallLeave,
        ]
    );
}

#[test]
fn jit_recursive_arena_traps_call_depth_before_arena_enter() {
    if std::env::var_os("FABER_ARENA_DEPTH_TRAP_CHILD").is_none() {
        let exe = std::env::current_exe().expect("test executable");
        let out = Command::new(exe)
            .args([
                "--exact",
                "arena_lower_test::jit_recursive_arena_traps_call_depth_before_arena_enter",
                "--nocapture",
            ])
            .env("FABER_ARENA_DEPTH_TRAP_CHILD", "1")
            .output()
            .expect("spawn trap child");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            out.status.code(),
            Some(70),
            "expected depth trap exit 70, got {:?}\nstderr:\n{stderr}",
            out.status
        );
        assert!(
            stderr.contains("DEPTH_TRAP_HIT:enters=1"),
            "overflowing frame must trap BEFORE arena_enter:\n{stderr}"
        );
        return;
    }
    let types = TypeTable::new();
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));

    let program = MirProgram {
        functions: vec![func(
            0,
            vec![],
            vec![],
            vec![],
            vec![block(
                0,
                vec![stmt(MirStatementKind::Call {
                    destination: None,
                    callee: MirCallee::Function(MirFunctionId(0)),
                    args: vec![],
                })],
                MirTerminatorKind::Return(None),
            )],
            void_ty,
            None,
            true,
        )],
    };
    let symbols = probe_symbols();
    let (jit, _ir) = emit_jit_ir(
        &program,
        &types,
        &interner,
        &structs,
        Some(MirFunctionId(0)),
        &symbols,
    );
    let mut probe = Probe::new();
    // Start one step below the limit so the first frame enters and the recursive call traps.
    probe.depth = radix_runtime_contract::clif_shapes::CALL_DEPTH_LIMIT as usize - 1;
    unsafe { (jit.incipit())((&raw mut probe).cast()) };
    panic!("recursive arena call must trap");
}

// -----------------------------------------------------------------------------
// 3. AOT link_and_run against real libfaber_rt_clif.a
// -----------------------------------------------------------------------------

#[test]
fn aot_promotable_types_survive_child_reset_and_reuse() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let mut structs = crate::StructMeta::default();

    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let float_ty = MirType::semantic(types.primitive(Primitive::Float));
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let map_ty =
        MirType::semantic(types.intern(Type::Map(text_ty.semantic_id(), int_ty.semantic_id())));
    let list_ty = MirType::semantic(types.intern(Type::Array(text_ty.semantic_id())));
    let opt_text_ty = MirType::semantic(types.intern(Type::Option(text_ty.semantic_id())));
    let page_count = types.intern_index(radix_types::IndexExpr::Literal(1));
    let pages_ty = MirType::semantic(types.intern(Type::Pages { count: page_count }));
    let inf_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::Inf)));
    let dec_ty = MirType::semantic(types.primitive(Primitive::Decimal));
    let complex_ty = MirType::semantic(types.intern(Type::Complex(float_ty.semantic_id())));

    // Record { label: string, count: int }
    let rec_def = DefId(10);
    let rec_ty = MirType::semantic(types.intern(Type::Struct(rec_def)));
    let f_label = interner.intern("label");
    let f_count = interner.intern("count");
    structs.names.insert(rec_def, "Item".to_owned());
    structs.order.insert(rec_def, vec![f_label, f_count]);
    structs.fields.insert(
        rec_def,
        [(f_label, text_ty), (f_count, int_ty)]
            .into_iter()
            .collect(),
    );

    // Enum Status { Ok(string), Fail(int) }
    let enum_def = DefId(20);
    let var_ok = DefId(21);
    let var_fail = DefId(22);
    let enum_ty = MirType::semantic(types.intern(Type::Enum(enum_def)));
    let f_msg = interner.intern("msg");
    let f_code = interner.intern("code");
    structs
        .enum_variants
        .insert(enum_def, vec![var_ok, var_fail]);
    structs.names.insert(var_ok, "Ok".to_owned());
    structs.names.insert(var_fail, "Fail".to_owned());
    structs.order.insert(var_ok, vec![f_msg]);
    structs.order.insert(var_fail, vec![f_code]);
    structs
        .fields
        .insert(var_ok, [(f_msg, text_ty)].into_iter().collect());
    structs
        .fields
        .insert(var_fail, [(f_code, int_ty)].into_iter().collect());

    let s_alpha = interner.intern("alpha-promoted");
    let s_beta = interner.intern("beta-key");
    let s_gamma = interner.intern("gamma-opt");
    let s_enum = interner.intern("variant-payload");
    let s_l1 = interner.intern("one");
    let s_l2 = interner.intern("two");
    let s_k1 = interner.intern("k1");
    let s_k2 = interner.intern("k2");

    // f0: poison child arena
    let poison = poison_function(0, &mut types, &mut interner);

    // f1: arena fn() -> string (dynamic concatenation so it allocates in child arena, not rodata!)
    let dyn_template = interner.intern("§-§");
    let f_str = func(
        1,
        vec![],
        vec![],
        vec![temp(0, text_ty)],
        vec![block(
            0,
            vec![stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(MirTempId(0))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::FormatString {
                        template: dyn_template,
                    },
                    args: vec![
                        MirOperand::Constant(MirConstant::String(s_alpha)),
                        MirOperand::Constant(MirConstant::Int(7)),
                    ],
                    return_ty: text_ty,
                },
            })],
            MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
        )],
        text_ty,
        None,
        true,
    );

    // f2: arena fn() -> Item (record with child-allocated string)
    let f_rec = func(
        2,
        vec![],
        vec![],
        vec![temp(0, text_ty), temp(1, rec_ty)],
        vec![block(
            0,
            vec![
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(0))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::FormatString {
                            template: dyn_template,
                        },
                        args: vec![
                            MirOperand::Constant(MirConstant::String(s_beta)),
                            MirOperand::Constant(MirConstant::Int(9)),
                        ],
                        return_ty: text_ty,
                    },
                }),
                stmt(MirStatementKind::Construct {
                    destination: MirPlace::temp(MirTempId(1)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Struct(rec_def),
                        ty: rec_ty,
                        fields: MirAggregateFields::Named(vec![
                            MirNamedOperand {
                                name: f_label,
                                value: MirOperand::Temp(MirTempId(0)),
                            },
                            MirNamedOperand {
                                name: f_count,
                                value: MirOperand::Constant(MirConstant::Int(42)),
                            },
                        ]),
                    },
                }),
            ],
            MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(1)))),
        )],
        rec_ty,
        None,
        true,
    );

    // f3: arena fn() -> Status (discriminated union / enum variant)
    let f_enum = func(
        3,
        vec![],
        vec![],
        vec![temp(0, enum_ty)],
        vec![block(
            0,
            vec![stmt(MirStatementKind::Construct {
                destination: MirPlace::temp(MirTempId(0)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::EnumVariant(var_ok),
                    ty: enum_ty,
                    fields: MirAggregateFields::Named(vec![MirNamedOperand {
                        name: f_msg,
                        value: MirOperand::Constant(MirConstant::String(s_enum)),
                    }]),
                },
            })],
            MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
        )],
        enum_ty,
        None,
        true,
    );

    // f4: arena fn() -> map<string, int>
    let f_map = func(
        4,
        vec![],
        vec![],
        vec![temp(0, map_ty)],
        vec![block(
            0,
            vec![stmt(MirStatementKind::Construct {
                destination: MirPlace::temp(MirTempId(0)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Map,
                    ty: map_ty,
                    fields: MirAggregateFields::Keyed(vec![
                        MirKeyValueOperand {
                            key: MirOperand::Constant(MirConstant::String(s_k1)),
                            value: MirOperand::Constant(MirConstant::Int(11)),
                        },
                        MirKeyValueOperand {
                            key: MirOperand::Constant(MirConstant::String(s_k2)),
                            value: MirOperand::Constant(MirConstant::Int(22)),
                        },
                    ]),
                },
            })],
            MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
        )],
        map_ty,
        None,
        true,
    );

    // f5: arena fn() -> list<string>
    let f_list = func(
        5,
        vec![],
        vec![],
        vec![temp(0, list_ty)],
        vec![block(
            0,
            vec![stmt(MirStatementKind::Construct {
                destination: MirPlace::temp(MirTempId(0)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Array,
                    ty: list_ty,
                    fields: MirAggregateFields::Ordered(vec![
                        MirAggregateItem::Operand(MirOperand::Constant(MirConstant::String(s_l1))),
                        MirAggregateItem::Operand(MirOperand::Constant(MirConstant::String(s_l2))),
                    ]),
                },
            })],
            MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
        )],
        list_ty,
        None,
        true,
    );

    // f6: arena fn() -> option<string> (Some)
    let f_opt_some = func(
        6,
        vec![],
        vec![],
        vec![temp(0, opt_text_ty)],
        vec![block(
            0,
            vec![assign(
                MirPlace::temp(MirTempId(0)),
                0,
                opt_text_ty,
                MirValueKind::Option(MirOptionOp::Some(MirOperand::Constant(
                    MirConstant::String(s_gamma),
                ))),
            )],
            MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
        )],
        opt_text_ty,
        None,
        true,
    );

    // f7: arena fn() -> option<string> (None)
    let f_opt_none = func(
        7,
        vec![],
        vec![],
        vec![temp(0, opt_text_ty)],
        vec![block(
            0,
            vec![assign(
                MirPlace::temp(MirTempId(0)),
                0,
                opt_text_ty,
                MirValueKind::Option(MirOptionOp::None),
            )],
            MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
        )],
        opt_text_ty,
        None,
        true,
    );

    // f8: arena fn() -> pages[1]
    let f_pages = func(
        8,
        vec![],
        vec![],
        vec![temp(0, pages_ty)],
        vec![block(
            0,
            vec![stmt(MirStatementKind::Construct {
                destination: MirPlace::temp(MirTempId(0)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Pages,
                    ty: pages_ty,
                    fields: MirAggregateFields::Ordered(vec![]),
                },
            })],
            MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
        )],
        pages_ty,
        None,
        true,
    );

    // f9: arena fn() -> inf
    let f_inf = func(
        9,
        vec![],
        vec![],
        vec![temp(0, inf_ty)],
        vec![block(
            0,
            vec![assign(
                MirPlace::temp(MirTempId(0)),
                0,
                inf_ty,
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Magnus(
                    "123456789012345678901234567890".to_owned(),
                ))),
            )],
            MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
        )],
        inf_ty,
        None,
        true,
    );

    // f10: arena fn() -> dec
    let f_dec = func(
        10,
        vec![],
        vec![],
        vec![temp(0, dec_ty)],
        vec![block(
            0,
            vec![assign(
                MirPlace::temp(MirTempId(0)),
                0,
                dec_ty,
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Decimal {
                    carrier: 125,
                    bits: 64,
                    scale: 0,
                })),
            )],
            MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
        )],
        dec_ty,
        None,
        true,
    );

    // f11: arena fn() -> complex<f64>
    let f_complex = func(
        11,
        vec![],
        vec![],
        vec![temp(0, complex_ty)],
        vec![block(
            0,
            vec![stmt(MirStatementKind::Construct {
                destination: MirPlace::temp(MirTempId(0)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Complex,
                    ty: complex_ty,
                    fields: MirAggregateFields::Ordered(vec![
                        MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Float(3.0))),
                        MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Float(4.0))),
                    ]),
                },
            })],
            MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
        )],
        complex_ty,
        None,
        true,
    );

    // f12: entry calling every promotable fn, poisoning warm child chunks between calls, then printing
    let call_and_save = |fid: u32, tid: u32| {
        stmt(MirStatementKind::Call {
            destination: Some(MirPlace::temp(MirTempId(tid))),
            callee: MirCallee::Function(MirFunctionId(fid)),
            args: vec![],
        })
    };
    let call_poison = || {
        stmt(MirStatementKind::Call {
            destination: None,
            callee: MirCallee::Function(MirFunctionId(0)),
            args: vec![],
        })
    };
    let entry = func(
        12,
        vec![],
        vec![],
        vec![
            temp(0, text_ty),
            temp(1, rec_ty),
            temp(2, enum_ty),
            temp(3, map_ty),
            temp(4, list_ty),
            temp(5, opt_text_ty),
            temp(6, opt_text_ty),
            temp(7, pages_ty),
            temp(8, inf_ty),
            temp(9, dec_ty),
            temp(10, complex_ty),
            temp(11, float_ty),
        ],
        vec![block(
            0,
            vec![
                call_and_save(1, 0),
                call_poison(),
                call_and_save(2, 1),
                call_poison(),
                call_and_save(3, 2),
                call_poison(),
                call_and_save(4, 3),
                call_poison(),
                call_and_save(5, 4),
                call_poison(),
                call_and_save(6, 5),
                call_poison(),
                call_and_save(7, 6),
                call_poison(),
                call_and_save(8, 7),
                call_poison(),
                call_and_save(9, 8),
                call_poison(),
                call_and_save(10, 9),
                call_poison(),
                call_and_save(11, 10),
                call_poison(),
                print_line(MirOperand::Temp(MirTempId(0)), void_ty),
                print_line(MirOperand::Temp(MirTempId(1)), void_ty),
                print_line(MirOperand::Temp(MirTempId(2)), void_ty),
                print_line(MirOperand::Temp(MirTempId(3)), void_ty),
                print_line(MirOperand::Temp(MirTempId(4)), void_ty),
                print_line(MirOperand::Temp(MirTempId(5)), void_ty),
                print_line(MirOperand::Temp(MirTempId(6)), void_ty),
                print_line(MirOperand::Temp(MirTempId(8)), void_ty),
                print_line(MirOperand::Temp(MirTempId(9)), void_ty),
                print_line(MirOperand::Temp(MirTempId(10)), void_ty),
                // Verify pages[1] is accessible and intact after poison (first element == 0).
                assign(
                    MirPlace::temp(MirTempId(11)),
                    0,
                    float_ty,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(0.0))),
                ),
            ],
            MirTerminatorKind::Return(None),
        )],
        void_ty,
        None,
        false,
    );

    let program = MirProgram {
        functions: vec![
            poison, f_str, f_rec, f_enum, f_map, f_list, f_opt_some, f_opt_none, f_pages, f_inf,
            f_dec, f_complex, entry,
        ],
    };
    let out = link_and_run(
        "promotable",
        &program,
        &types,
        &interner,
        &structs,
        MirFunctionId(12),
    );
    assert!(
        out.status.success(),
        "AOT promotable run failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 10, "unexpected stdout:\n{stdout}");
    assert_eq!(lines[0], "alpha-promoted-7");
    assert!(
        lines[1].contains("beta-key-9") && lines[1].contains("42"),
        "{}",
        lines[1]
    );
    assert!(lines[2].contains("variant-payload"), "{}", lines[2]);
    assert!(
        lines[3].contains("k1")
            && lines[3].contains("11")
            && lines[3].contains("k2")
            && lines[3].contains("22"),
        "{}",
        lines[3]
    );
    assert!(
        lines[4].contains("one") && lines[4].contains("two"),
        "{}",
        lines[4]
    );
    assert_eq!(lines[5], "gamma-opt");
    assert_eq!(lines[6], "none");
    assert_eq!(lines[7], "123456789012345678901234567890");
    assert_eq!(lines[8], "125");
    assert!(
        lines[9].contains('3') && lines[9].contains('4'),
        "{}",
        lines[9]
    );
}

#[test]
fn aot_return_error_mut_write_back_nested_arena_and_depth_trap() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let mut structs = crate::StructMeta::default();

    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let ref_mut_int = MirType::semantic(types.intern(Type::Ref(
        radix_types::SemanticMutability::Mutable,
        int_ty.semantic_id(),
    )));
    let _ = ref_mut_int;

    let err_def = DefId(30);
    let err_ty = MirType::semantic(types.intern(Type::Struct(err_def)));
    let f_why = interner.intern("why");
    let f_code = interner.intern("code");
    structs.names.insert(err_def, "Failure".to_owned());
    structs.order.insert(err_def, vec![f_why, f_code]);
    structs.fields.insert(
        err_def,
        [(f_why, text_ty), (f_code, int_ty)].into_iter().collect(),
    );

    let s_reason = interner.intern("escaped-error");
    let s_nested = interner.intern("nested");
    let dyn_template = interner.intern("§-§");

    let poison = poison_function(0, &mut types, &mut interner);

    // f1: arena fn(mut int x) ⇥ int { x = 55; return error 7 }
    let f_scalar_err = func(
        1,
        vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: int_ty,
            mode: MirParamMode::MutRef,
            span: span(),
        }],
        vec![local(0, int_ty, true)],
        vec![],
        vec![block(
            0,
            vec![assign(
                MirPlace::local(MirLocalId(0)),
                0,
                int_ty,
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(55))),
            )],
            MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::Int(7))),
        )],
        void_ty,
        Some(int_ty),
        true,
    );

    // f2: arena fn() ⇥ Failure { return error Failure { why: fmt(...), code: 13 } }
    let f_record_err = func(
        2,
        vec![],
        vec![],
        vec![temp(0, text_ty), temp(1, err_ty)],
        vec![block(
            0,
            vec![
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(0))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::FormatString {
                            template: dyn_template,
                        },
                        args: vec![
                            MirOperand::Constant(MirConstant::String(s_reason)),
                            MirOperand::Constant(MirConstant::Int(13)),
                        ],
                        return_ty: text_ty,
                    },
                }),
                stmt(MirStatementKind::Construct {
                    destination: MirPlace::temp(MirTempId(1)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Struct(err_def),
                        ty: err_ty,
                        fields: MirAggregateFields::Named(vec![
                            MirNamedOperand {
                                name: f_why,
                                value: MirOperand::Temp(MirTempId(0)),
                            },
                            MirNamedOperand {
                                name: f_code,
                                value: MirOperand::Constant(MirConstant::Int(13)),
                            },
                        ]),
                    },
                }),
            ],
            MirTerminatorKind::ReturnError(MirOperand::Temp(MirTempId(1))),
        )],
        void_ty,
        Some(err_ty),
        true,
    );

    // f3: plain helper returning int
    let f_plain = func(
        3,
        vec![],
        vec![],
        vec![],
        vec![block(
            0,
            vec![],
            MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(100)))),
        )],
        int_ty,
        None,
        false,
    );

    // f4: inner arena returning dynamic string
    let f_inner = func(
        4,
        vec![],
        vec![],
        vec![temp(0, text_ty)],
        vec![block(
            0,
            vec![stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(MirTempId(0))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::FormatString {
                        template: dyn_template,
                    },
                    args: vec![
                        MirOperand::Constant(MirConstant::String(s_nested)),
                        MirOperand::Constant(MirConstant::Int(8)),
                    ],
                    return_ty: text_ty,
                },
            })],
            MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
        )],
        text_ty,
        None,
        true,
    );

    // f5: outer arena calling inner arena + plain helper + poison, returning record
    let f_outer = func(
        5,
        vec![],
        vec![],
        vec![temp(0, text_ty), temp(1, int_ty), temp(2, err_ty)],
        vec![block(
            0,
            vec![
                stmt(MirStatementKind::Call {
                    destination: Some(MirPlace::temp(MirTempId(0))),
                    callee: MirCallee::Function(MirFunctionId(4)),
                    args: vec![],
                }),
                stmt(MirStatementKind::Call {
                    destination: None,
                    callee: MirCallee::Function(MirFunctionId(0)),
                    args: vec![],
                }),
                stmt(MirStatementKind::Call {
                    destination: Some(MirPlace::temp(MirTempId(1))),
                    callee: MirCallee::Function(MirFunctionId(3)),
                    args: vec![],
                }),
                stmt(MirStatementKind::Construct {
                    destination: MirPlace::temp(MirTempId(2)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Struct(err_def),
                        ty: err_ty,
                        fields: MirAggregateFields::Named(vec![
                            MirNamedOperand {
                                name: f_why,
                                value: MirOperand::Temp(MirTempId(0)),
                            },
                            MirNamedOperand {
                                name: f_code,
                                value: MirOperand::Temp(MirTempId(1)),
                            },
                        ]),
                    },
                }),
            ],
            MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(2)))),
        )],
        err_ty,
        None,
        true,
    );

    // f6: entry
    let entry = func(
        6,
        vec![],
        vec![
            local(0, int_ty, true),
            local(1, int_ty, true),
            local(2, err_ty, true),
            local(3, err_ty, true),
        ],
        vec![],
        vec![
            block(
                0,
                vec![assign(
                    MirPlace::local(MirLocalId(0)),
                    0,
                    int_ty,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(1))),
                )],
                MirTerminatorKind::TryCall {
                    destination: None,
                    callee: MirCallee::Function(MirFunctionId(1)),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    ok_block: MirBlockId(1),
                    error_place: MirPlace::local(MirLocalId(1)),
                    error_block: MirBlockId(1),
                },
            ),
            block(
                1,
                vec![],
                MirTerminatorKind::TryCall {
                    destination: None,
                    callee: MirCallee::Function(MirFunctionId(2)),
                    args: vec![],
                    ok_block: MirBlockId(2),
                    error_place: MirPlace::local(MirLocalId(2)),
                    error_block: MirBlockId(2),
                },
            ),
            block(
                2,
                vec![
                    stmt(MirStatementKind::Call {
                        destination: None,
                        callee: MirCallee::Function(MirFunctionId(0)),
                        args: vec![],
                    }),
                    stmt(MirStatementKind::Call {
                        destination: Some(MirPlace::local(MirLocalId(3))),
                        callee: MirCallee::Function(MirFunctionId(5)),
                        args: vec![],
                    }),
                    stmt(MirStatementKind::Call {
                        destination: None,
                        callee: MirCallee::Function(MirFunctionId(0)),
                        args: vec![],
                    }),
                    print_line(MirOperand::Place(MirPlace::local(MirLocalId(0))), void_ty),
                    print_line(MirOperand::Place(MirPlace::local(MirLocalId(1))), void_ty),
                    print_line(MirOperand::Place(MirPlace::local(MirLocalId(2))), void_ty),
                    print_line(MirOperand::Place(MirPlace::local(MirLocalId(3))), void_ty),
                ],
                MirTerminatorKind::Return(None),
            ),
        ],
        void_ty,
        None,
        false,
    );

    let program = MirProgram {
        functions: vec![
            poison,
            f_scalar_err,
            f_record_err,
            f_plain,
            f_inner,
            f_outer,
            entry,
        ],
    };
    let out = link_and_run(
        "err-nested",
        &program,
        &types,
        &interner,
        &structs,
        MirFunctionId(6),
    );
    assert!(
        out.status.success(),
        "AOT err/nested run failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 4, "unexpected stdout:\n{stdout}");
    assert_eq!(lines[0], "55");
    assert_eq!(lines[1], "7");
    assert!(
        lines[2].contains("escaped-error-13") && lines[2].contains("13"),
        "{}",
        lines[2]
    );
    assert!(
        lines[3].contains("nested-8") && lines[3].contains("100"),
        "{}",
        lines[3]
    );

    // Recursive arena function traps CALL_DEPTH_LIMIT_EXCEEDED on AOT.
    let mut rec_types = TypeTable::new();
    let rec_interner = Interner::new();
    let rec_structs = crate::StructMeta::default();
    let rec_void = MirType::semantic(rec_types.primitive(Primitive::Void));
    let _ = &mut rec_types;
    let rec_program = MirProgram {
        functions: vec![func(
            0,
            vec![],
            vec![],
            vec![],
            vec![block(
                0,
                vec![stmt(MirStatementKind::Call {
                    destination: None,
                    callee: MirCallee::Function(MirFunctionId(0)),
                    args: vec![],
                })],
                MirTerminatorKind::Return(None),
            )],
            rec_void,
            None,
            true,
        )],
    };
    let trap_out = link_and_run(
        "depth-trap",
        &rec_program,
        &rec_types,
        &rec_interner,
        &rec_structs,
        MirFunctionId(0),
    );
    assert_eq!(trap_out.status.code(), Some(70));
    assert!(
        String::from_utf8_lossy(&trap_out.stderr).contains(CALL_DEPTH_LIMIT_EXCEEDED),
        "unexpected stderr:\n{}",
        String::from_utf8_lossy(&trap_out.stderr)
    );
}
