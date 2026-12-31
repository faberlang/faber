//! C1/C3 proof: objects emitted from hand-built MIR link with the runtime
//! archive via `cc` and run (goal `radix-mir-clif`, units C1 and C3).
//!
//! The archive is `runtime/clif`'s staticlib. This crate cannot name it as a
//! dev-dependency (compiler crates never depend on `runtime/*`), and a plain
//! `cargo test` links only the rlib, so the test builds the archive itself with
//! the same `cargo` into the profile directory it is running from. A failed
//! build fails the test loudly rather than skipping.

#[path = "link_and_run/call_depth_test.rs"]
mod call_depth_test;
#[path = "link_and_run/compact_field_test.rs"]
mod compact_field_test;
#[path = "link_and_run/matrix_copy_test.rs"]
mod matrix_copy_test;
#[path = "link_and_run/matrix_test.rs"]
mod matrix_test;
#[path = "link_and_run/packed_test.rs"]
mod packed_test;
#[path = "link_and_run/retention_test.rs"]
mod retention_test;
#[path = "link_and_run/tensor_topk_test.rs"]
mod tensor_topk_test;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{Duration, Instant, SystemTime};

use radix_hir::DefId;
use radix_lexer::{Interner, Span};
use radix_mir::*;
use radix_runtime_contract::trap::text::{
    ASCII_PACK_NEGATIVE_SOURCE, ASCII_PACK_WIDTH_OVERFLOW, LIST_INDEX_OUT_OF_BOUNDS,
    MUT_UNION_MEMBER_CHANGED, NEGATIVE_INDEX,
};
use radix_types::{
    FuncSig, IndexExpr, InstansPrecision, NumericWidth, ParamType, Primitive, SemanticParamMode,
    Type, TypeTable,
};

/// The four tests in this executable run concurrently, and each one builds the
/// same archive into the same profile directory. Holding this lock for the
/// whole `cargo` invocation plus the archive check serializes them so only one
/// `cargo build` runs inside the test binary at a time.
static ARCHIVE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Wait out a rebuild window opened by a `cargo` in another process sharing
/// this target directory: `cargo build` can exit zero while the `.a` is
/// momentarily absent. Poll with a bounded wait before the loud assert.
fn wait_for_archive(archive: &Path) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while !archive.exists() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// A failed `cargo build` is transient when a concurrent workspace pass is
/// rebuilding or tearing this tree down underneath it: a vanished manifest or
/// source path, or a file-lock wait. A real diagnostic keeps the loud assert.
fn is_transient_build_failure(output: &str) -> bool {
    [
        "failed to find a workspace root",
        "No such file or directory",
        "Blocking waiting for file lock",
    ]
    .iter()
    .any(|marker| output.contains(marker))
}

/// Record the newest modification time of any file under `dir`, recursively.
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

/// Whether `archive` was built from the current `runtime/clif/src` tree: it
/// exists and is at least as new as every file under that directory. A missing
/// archive, an unreadable source tree, or an older archive keeps the build path.
fn archive_is_current(archive: &Path) -> bool {
    let Ok(built) = std::fs::metadata(archive).and_then(|metadata| metadata.modified()) else {
        return false;
    };
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../runtime/clif/src");
    let mut newest = None;
    newest_mtime(&source, &mut newest);
    newest.is_some_and(|newest| built >= newest)
}

/// Build `faber-host-clif` into the profile directory this test executable
/// lives in (`<target>/<profile>/deps/<exe>`) and return the archive path.
///
/// The workspace `--no-run` pass that produced this executable also built the
/// staticlib from this same tree moments earlier, so when the archive is there
/// and not older than the runtime sources it is reused as-is: a second `cargo`
/// only queues on the target-directory file lock the workspace pass and its
/// parallel lanes are holding, and burns the executable's deadline doing it.
///
/// Otherwise a concurrent tree teardown can fail one `cargo` invocation
/// transiently; up to three attempts are made. If every attempt fails but
/// `libfaber_rt_clif.a` already sits in the profile directory, that archive is
/// returned instead of asserting; only a genuinely absent archive keeps the
/// loud assert.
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
    let mut command = Command::new(env!("CARGO"));
    command
        .args(["build", "--locked", "-p", "faber-host-clif"])
        .arg("--target-dir")
        .arg(target_dir)
        .current_dir(env!("CARGO_MANIFEST_DIR"));
    if profile != "debug" {
        command.args(["--profile", profile]);
    }
    // Hold the guard through both the build and the check below.
    let _guard = ARCHIVE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    if archive_is_current(&archive) {
        wait_for_archive(&archive);
        return archive;
    }

    let mut last_failure = None;
    for attempt in 1..=3 {
        if attempt > 1 {
            std::thread::sleep(Duration::from_secs(5));
        }
        let build_result = command
            .output()
            .expect("run cargo build -p faber-host-clif");
        if build_result.status.success() {
            break;
        }
        let output = format!(
            "{}{}",
            String::from_utf8_lossy(&build_result.stdout),
            String::from_utf8_lossy(&build_result.stderr),
        );
        assert!(
            is_transient_build_failure(&output),
            "cargo build -p faber-host-clif failed: {output}",
        );
        last_failure = Some(output);
    }

    wait_for_archive(&archive);
    assert!(
        archive.exists(),
        "cargo build did not produce {}{}",
        archive.display(),
        last_failure
            .map(|output| format!(": {output}"))
            .unwrap_or_default(),
    );
    archive
}

/// Copy the shared runtime archive into the private scratch directory as one
/// atomic snapshot.
///
/// A plain copy straight onto the final path is torn when a `cargo` pass
/// sharing this target directory replaces or momentarily removes
/// `libfaber_rt_clif.a` mid-copy: `cc` then links a truncated snapshot and the
/// program fails, or misbehaves. The copy lands in `<archive>.tmp` inside the
/// already-private directory and is renamed into place only when complete, so
/// the final path is either absent or a whole archive. A vanished source — the
/// same rebuild window `wait_for_archive` covers — is retried a few times.
fn snapshot_archive(source: &Path, archive: &Path) {
    let partial = archive.with_file_name("libfaber_rt_clif.a.tmp");
    let mut last_failure = None;
    for attempt in 1..=3 {
        if attempt > 1 {
            std::thread::sleep(Duration::from_millis(200));
        }
        match std::fs::copy(source, &partial) {
            Ok(_) => {
                std::fs::rename(&partial, archive).expect("publish the runtime archive snapshot");
                return;
            }
            Err(error) => {
                last_failure = Some(error);
                wait_for_archive(source);
            }
        }
    }
    panic!(
        "snapshot the runtime archive {}: {}",
        source.display(),
        last_failure
            .map(|error| error.to_string())
            .unwrap_or_default(),
    );
}

fn span() -> Span {
    Span::default()
}

fn statement(kind: MirStatementKind) -> MirStatement {
    MirStatement { kind, span: span() }
}

fn terminator(kind: MirTerminatorKind) -> MirTerminator {
    MirTerminator { kind, span: span() }
}

fn block(id: u32, statements: Vec<MirStatement>, kind: MirTerminatorKind) -> MirBlock {
    MirBlock {
        id: MirBlockId(id),
        statements,
        terminator: terminator(kind),
        span: span(),
    }
}

fn local(id: u32, ty: MirType) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: false,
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
    statement(MirStatementKind::Assign {
        place,
        value: MirValue {
            id: MirValueId(id),
            kind,
            ty,
            span: span(),
        },
    })
}

fn binary(op: MirBinOp, lhs: MirOperand, rhs: MirOperand) -> MirValueKind {
    MirValueKind::Binary { op, lhs, rhs }
}

use radix_mir_clif_abi::test_support as console_fixture_test;
use radix_mir_clif_abi::test_support::line as nota;
fn function(
    id: u32,
    params: Vec<MirParam>,
    locals: Vec<MirLocal>,
    temps: Vec<MirTemp>,
    blocks: Vec<MirBlock>,
    return_ty: MirType,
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
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    }
}

/// `fact(n)` recursive, plus an `incipit` that prints `fact(10)`, a float and
/// a bool. Function 1 is the entry; `tail` appends statements to it.
fn fixture(tail: Vec<MirStatement>, extra_temps: Vec<MirTemp>) -> (MirProgram, TypeTable) {
    let types = TypeTable::new();
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let float = MirType::semantic(types.primitive(Primitive::Float));
    let bivalens = MirType::semantic(types.primitive(Primitive::Bool));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let n = MirLocalId(0);
    let place_n = || MirOperand::Place(MirPlace::local(n));
    let fact = function(
        0,
        vec![MirParam {
            local: n,
            name: None,
            ty: number,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        vec![MirLocal {
            id: n,
            name: None,
            ty: number,
            mutable: false,
            span: span(),
        }],
        vec![
            temp(0, bivalens),
            temp(1, number),
            temp(2, number),
            temp(3, number),
        ],
        vec![
            block(
                0,
                vec![assign(
                    MirPlace::temp(MirTempId(0)),
                    0,
                    bivalens,
                    binary(
                        MirBinOp::LtEq,
                        place_n(),
                        MirOperand::Constant(MirConstant::Int(1)),
                    ),
                )],
                MirTerminatorKind::Branch {
                    condition: MirOperand::Temp(MirTempId(0)),
                    then_block: MirBlockId(1),
                    else_block: MirBlockId(2),
                },
            ),
            block(
                1,
                vec![],
                MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(1)))),
            ),
            block(
                2,
                vec![
                    assign(
                        MirPlace::temp(MirTempId(1)),
                        1,
                        number,
                        binary(
                            MirBinOp::Sub,
                            place_n(),
                            MirOperand::Constant(MirConstant::Int(1)),
                        ),
                    ),
                    statement(MirStatementKind::Call {
                        destination: Some(MirPlace::temp(MirTempId(2))),
                        callee: MirCallee::Function(MirFunctionId(0)),
                        args: vec![MirOperand::Temp(MirTempId(1))],
                    }),
                    assign(
                        MirPlace::temp(MirTempId(3)),
                        2,
                        number,
                        binary(MirBinOp::Mul, place_n(), MirOperand::Temp(MirTempId(2))),
                    ),
                ],
                MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(3)))),
            ),
        ],
        number,
    );
    let mut statements = vec![
        statement(MirStatementKind::Call {
            destination: Some(MirPlace::temp(MirTempId(0))),
            callee: MirCallee::Function(MirFunctionId(0)),
            args: vec![MirOperand::Constant(MirConstant::Int(10))],
        }),
        nota(MirOperand::Temp(MirTempId(0)), vacuum),
        nota(MirOperand::Constant(MirConstant::Float(1.5)), vacuum),
        nota(MirOperand::Constant(MirConstant::Bool(true)), vacuum),
    ];
    statements.extend(tail);
    let mut temps = vec![temp(0, number)];
    temps.extend(extra_temps);
    let incipit = function(
        1,
        vec![],
        vec![],
        temps,
        vec![block(0, statements, MirTerminatorKind::Return(None))],
        vacuum,
    );
    let _ = float;
    (
        MirProgram {
            functions: vec![fact, incipit],
        },
        types,
    )
}

fn build_and_run(
    name: &str,
    program: &MirProgram,
    types: &TypeTable,
    interner: &mut Interner,
) -> Output {
    build_and_run_emitter(name, program, types, interner, false)
}

/// [`build_and_run`] with the emission mode chosen: a host-tensor route or the
/// plain object route. The archive serves the tensor ABI either way; without a
/// route, emission itself refuses tensor values.
fn build_and_run_emitter(
    name: &str,
    program: &MirProgram,
    types: &TypeTable,
    interner: &mut Interner,
    host_tensors: bool,
) -> Output {
    build_and_run_with_structs(
        name,
        program,
        types,
        interner,
        host_tensors,
        &radix_mir_clif::StructMeta::default(),
    )
}

fn build_and_run_with_structs(
    name: &str,
    program: &MirProgram,
    types: &TypeTable,
    interner: &mut Interner,
    host_tensors: bool,
    structs: &radix_mir_clif::StructMeta,
) -> Output {
    build_and_inspect(
        name,
        program,
        types,
        interner,
        host_tensors,
        structs,
        |_| {},
    )
}

fn build_and_inspect(
    name: &str,
    program: &MirProgram,
    types: &TypeTable,
    interner: &Interner,
    host_tensors: bool,
    structs: &radix_mir_clif::StructMeta,
    inspect: impl FnOnce(&Path),
) -> Output {
    let (program, types, interner) =
        console_fixture_test::finish(&program, &types, &interner, true);
    let route = radix_mir_clif::capability::DeviceRoute::default();
    let (program, types, interner) = (&program, &types, &interner);
    let object = if host_tensors {
        radix_mir_clif::emit_program_with_device(
            program,
            types,
            interner,
            Some(MirFunctionId(1)),
            ["true", "false", "none", "tuple"].map(str::to_owned),
            structs,
            Some(&route),
        )
        .expect("object emission succeeds")
    } else {
        radix_mir_clif::emit_program(
            program,
            types,
            interner,
            Some(MirFunctionId(1)),
            ["true", "false", "none", "tuple"].map(str::to_owned),
            structs,
        )
        .expect("object emission succeeds")
    };

    // tempfile gives each concurrent test process a private scratch directory
    // and removes the whole tree on success or when an assertion unwinds.
    let dir = tempfile::Builder::new()
        .prefix(&format!("radix-mir-clif-{name}-"))
        .tempdir()
        .expect("temp dir");
    let object_path = dir.path().join("program.o");
    std::fs::write(&object_path, &object.bytes).expect("write object");
    let executable = dir.path().join("program");

    // Link a snapshot of the runtime archive, never the shared
    // `<target>/<profile>/libfaber_rt_clif.a` itself. Any concurrent `cargo`
    // pass in this target directory can replace or momentarily remove that
    // archive between `build_archive()` returning and `cc` opening it, which
    // fails the link; a private copy cannot be pulled out from under `cc`.
    let archive = dir.path().join("libfaber_rt_clif.a");
    let source_archive = match std::env::var_os("FABER_CLIF_PREBUILT_ARCHIVE") {
        Some(path) => std::path::PathBuf::from(path),
        None => build_archive(),
    };
    snapshot_archive(&source_archive, &archive);

    // The platform dead-strip flag is load-bearing (design review):
    // without it the same link measured 13 MB. A Rust staticlib also needs
    // the system libraries on Linux.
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
        "cc link failed: {}{}",
        String::from_utf8_lossy(&linked.stdout),
        String::from_utf8_lossy(&linked.stderr),
    );
    inspect(&executable);
    Command::new(&executable)
        .output()
        .expect("run linked program")
}

/// Decoding an integer-valued JSON field into an f32 struct slot must apply the
/// destination's binary32 rounding before the record is observed through a projection.
#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn json_integer_payload_rounds_to_f32_struct_field() {
    let (mut program, mut types) = fixture(vec![], vec![]);
    let json = MirType::semantic(types.primitive(Primitive::Json));
    let f32_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32)));
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let record_def = DefId(42);
    let record = MirType::semantic(types.intern(Type::Struct(record_def)));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let mut interner = Interner::new();
    let field = interner.intern("measurement");
    let key = interner.intern("measurement");

    let mut structs = radix_mir_clif::StructMeta::default();
    structs.order.insert(record_def, vec![field]);
    structs
        .fields
        .insert(record_def, [(field, f32_ty)].into_iter().collect());
    structs.names.insert(record_def, "Measurement".to_owned());

    let entry = &mut program.functions[1];
    entry.temps.push(temp(1, boolean));
    entry.locals = vec![
        MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: json,
            mutable: false,
            span: span(),
        },
        MirLocal {
            id: MirLocalId(1),
            name: None,
            ty: record,
            mutable: false,
            span: span(),
        },
    ];
    let mut projected_field = MirPlace::local(MirLocalId(1));
    projected_field
        .projections
        .push(MirProjection::Field(field));
    entry.blocks[0].statements.extend([
        statement(MirStatementKind::Construct {
            destination: MirPlace::local(MirLocalId(0)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Map,
                ty: json,
                fields: MirAggregateFields::Keyed(vec![MirKeyValueOperand {
                    key: MirOperand::Constant(MirConstant::String(key)),
                    value: MirOperand::Constant(MirConstant::Int(16_777_217)),
                }]),
            },
        }),
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(1))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: json,
                    target_ty: record,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                return_ty: record,
            },
        }),
        assign(
            MirPlace::temp(MirTempId(1)),
            20,
            boolean,
            binary(
                MirBinOp::Eq,
                MirOperand::Place(projected_field),
                MirOperand::Constant(MirConstant::Float(16_777_217.0)),
            ),
        ),
        nota(MirOperand::Temp(MirTempId(1)), vacuum),
    ]);

    let run = build_and_run_with_structs(
        "json-f32-struct-field",
        &program,
        &types,
        &mut interner,
        false,
        &structs,
    );
    assert!(
        run.status.success(),
        "exit {:?}: {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "3628800\n1.5\ntrue\nfalse\n"
    );
}

#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn collection_map_calls_a_function_value_held_in_a_local() {
    let mut types = TypeTable::new();
    let number_id = types.primitive(Primitive::Int);
    let list_id = types.array(number_id);
    let callback_id = types.function(FuncSig {
        type_params: Vec::new(),
        params: vec![ParamType {
            ty: number_id,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: number_id,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    });
    let number = MirType::semantic(number_id);
    let list = MirType::semantic(list_id);
    let callback = MirType::semantic(callback_id);
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let bivalens = MirType::semantic(types.primitive(Primitive::Bool));

    let mapper = function(
        0,
        vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: number,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: number,
            mutable: false,
            span: span(),
        }],
        vec![temp(0, number)],
        vec![block(
            0,
            vec![assign(
                MirPlace::temp(MirTempId(0)),
                0,
                number,
                binary(
                    MirBinOp::Add,
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Constant(MirConstant::Int(1)),
                ),
            )],
            MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
        )],
        number,
    );
    let source = MirPlace::local(MirLocalId(0));
    let callback_place = MirPlace::local(MirLocalId(1));
    let result = MirPlace::local(MirLocalId(2));
    let index = MirPlace::local(MirLocalId(3));
    let mut item = source.clone();
    item.projections
        .push(MirProjection::Index(MirOperand::Place(index.clone())));
    let entry = function(
        1,
        vec![],
        vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: list,
                mutable: false,
                span: span(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: callback,
                mutable: false,
                span: span(),
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: list,
                mutable: true,
                span: span(),
            },
            MirLocal {
                id: MirLocalId(3),
                name: None,
                ty: number,
                mutable: true,
                span: span(),
            },
        ],
        vec![
            temp(0, number),
            temp(1, bivalens),
            temp(2, number),
            temp(3, number),
        ],
        vec![
            block(
                0,
                vec![
                    statement(MirStatementKind::Construct {
                        destination: source.clone(),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Array,
                            ty: list,
                            fields: MirAggregateFields::Ordered(vec![
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    1,
                                ))),
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    2,
                                ))),
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    3,
                                ))),
                            ]),
                        },
                    }),
                    assign(
                        callback_place.clone(),
                        1,
                        callback,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Function(
                            MirFunctionId(0),
                        ))),
                    ),
                    statement(MirStatementKind::Construct {
                        destination: result.clone(),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Array,
                            ty: list,
                            fields: MirAggregateFields::Ordered(Vec::new()),
                        },
                    }),
                    assign(
                        index.clone(),
                        2,
                        number,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
                    ),
                    statement(MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(MirTempId(0))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::Length),
                            args: vec![MirOperand::Place(source.clone())],
                            return_ty: number,
                        },
                    }),
                ],
                MirTerminatorKind::Goto(MirBlockId(1)),
            ),
            block(
                1,
                vec![assign(
                    MirPlace::temp(MirTempId(1)),
                    3,
                    bivalens,
                    binary(
                        MirBinOp::Lt,
                        MirOperand::Place(index.clone()),
                        MirOperand::Temp(MirTempId(0)),
                    ),
                )],
                MirTerminatorKind::Branch {
                    condition: MirOperand::Temp(MirTempId(1)),
                    then_block: MirBlockId(2),
                    else_block: MirBlockId(3),
                },
            ),
            block(
                2,
                vec![
                    assign(
                        MirPlace::temp(MirTempId(2)),
                        4,
                        number,
                        MirValueKind::Operand(MirOperand::Place(item)),
                    ),
                    statement(MirStatementKind::Call {
                        destination: Some(MirPlace::temp(MirTempId(3))),
                        callee: MirCallee::Value(MirOperand::Place(callback_place)),
                        args: vec![MirOperand::Temp(MirTempId(2))],
                    }),
                    statement(MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::Append),
                            args: vec![
                                MirOperand::Place(result.clone()),
                                MirOperand::Temp(MirTempId(3)),
                            ],
                            return_ty: vacuum,
                        },
                    }),
                    assign(
                        index.clone(),
                        5,
                        number,
                        binary(
                            MirBinOp::Add,
                            MirOperand::Place(index),
                            MirOperand::Constant(MirConstant::Int(1)),
                        ),
                    ),
                ],
                MirTerminatorKind::Goto(MirBlockId(1)),
            ),
            block(
                3,
                vec![nota(MirOperand::Place(result), vacuum)],
                MirTerminatorKind::Return(None),
            ),
        ],
        vacuum,
    );
    let program = MirProgram {
        functions: vec![mapper, entry],
    };
    let run = build_and_run("map-function-value", &program, &types, &mut Interner::new());
    assert!(
        run.status.success(),
        "native execution failed: {}",
        String::from_utf8_lossy(&run.stderr),
    );
    assert_eq!(String::from_utf8_lossy(&run.stdout), "[2, 3, 4]\n");
}

#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn nested_dynamic_map_projects_after_recovery_capable_unboxing() {
    let (mut program, mut types) = fixture(vec![], vec![]);
    let text = MirType::semantic(types.primitive(Primitive::String));
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let value = MirType::semantic(types.primitive(Primitive::Value));
    let nested_map = MirType::semantic(types.map(text.semantic_id(), number.semantic_id()));
    let outer_map = MirType::semantic(types.map(text.semantic_id(), nested_map.semantic_id()));
    let projected_maps = MirType::semantic(types.array(nested_map.semantic_id()));
    let mut interner = Interner::new();
    let answer = interner.intern("answer");
    let nested = interner.intern("nested");
    let main = &mut program.functions[1];
    main.locals = (0..6)
        .map(|id| {
            let ty = match id {
                0 | 5 => nested_map,
                1 | 3 | 4 => outer_map,
                2 => value,
                _ => unreachable!(),
            };
            MirLocal {
                id: MirLocalId(id),
                name: None,
                ty,
                mutable: false,
                span: span(),
            }
        })
        .collect();
    main.temps.push(temp(1, projected_maps));
    main.temps.push(temp(2, number));
    main.blocks[0].statements.extend([
        statement(MirStatementKind::Construct {
            destination: MirPlace::local(MirLocalId(0)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Map,
                ty: nested_map,
                fields: MirAggregateFields::Keyed(vec![MirKeyValueOperand {
                    key: MirOperand::Constant(MirConstant::String(answer)),
                    value: MirOperand::Constant(MirConstant::Int(42)),
                }]),
            },
        }),
        statement(MirStatementKind::Construct {
            destination: MirPlace::local(MirLocalId(1)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Map,
                ty: outer_map,
                fields: MirAggregateFields::Keyed(vec![MirKeyValueOperand {
                    key: MirOperand::Constant(MirConstant::String(nested)),
                    value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                }]),
            },
        }),
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(2))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: outer_map,
                    target_ty: value,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                return_ty: value,
            },
        }),
        statement(MirStatementKind::Construct {
            destination: MirPlace::local(MirLocalId(3)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Map,
                ty: outer_map,
                fields: MirAggregateFields::Keyed(Vec::new()),
            },
        }),
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(4))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: value,
                    target_ty: outer_map,
                    params: Vec::new(),
                    recovery: Some(MirOperand::Place(MirPlace::local(MirLocalId(3)))),
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                return_ty: outer_map,
            },
        }),
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(1))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::Values),
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(4)))],
                return_ty: projected_maps,
            },
        }),
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(5))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::Index),
                args: vec![
                    MirOperand::Temp(MirTempId(1)),
                    MirOperand::Constant(MirConstant::Int(0)),
                ],
                return_ty: nested_map,
            },
        }),
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(2))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::Length),
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(5)))],
                return_ty: number,
            },
        }),
        nota(
            MirOperand::Temp(MirTempId(2)),
            MirType::semantic(types.primitive(Primitive::Void)),
        ),
    ]);

    let run = build_and_run("nested-dyn-map-projection", &program, &types, &mut interner);
    assert!(
        run.status.success(),
        "exit {:?}: {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "3628800\n1.5\ntrue\n1\n",
        "nested map projection must read the raw nested map after valor unboxing"
    );
}

#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn boxed_collection_record_round_trips_as_the_same_record() {
    let (mut program, mut types) = fixture(vec![], vec![]);
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let list = MirType::semantic(types.array(number.semantic_id()));
    let value = MirType::semantic(types.primitive(Primitive::Value));
    let definition = DefId(91);
    let record = MirType::semantic(types.intern(Type::Struct(definition)));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let mut interner = Interner::new();
    let field = interner.intern("samples");

    let entry = &mut program.functions[1];
    entry.locals = [list, record, value, record]
        .into_iter()
        .enumerate()
        .map(|(id, ty)| MirLocal {
            id: MirLocalId(u32::try_from(id).expect("four local ids fit")),
            name: None,
            ty,
            mutable: false,
            span: span(),
        })
        .collect();
    entry.temps.push(temp(1, number));
    let mut decoded_samples = MirPlace::local(MirLocalId(3));
    decoded_samples
        .projections
        .push(MirProjection::Field(field));
    entry.blocks[0].statements.extend([
        statement(MirStatementKind::Construct {
            destination: MirPlace::local(MirLocalId(0)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: list,
                fields: MirAggregateFields::Ordered(vec![
                    MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(4))),
                    MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(9))),
                ]),
            },
        }),
        statement(MirStatementKind::Construct {
            destination: MirPlace::local(MirLocalId(1)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Struct(definition),
                ty: record,
                fields: MirAggregateFields::Named(vec![MirNamedOperand {
                    name: field,
                    value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                }]),
            },
        }),
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(2))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: record,
                    target_ty: value,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                return_ty: value,
            },
        }),
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(3))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: value,
                    target_ty: record,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                return_ty: record,
            },
        }),
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(1))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::Length),
                args: vec![MirOperand::Place(decoded_samples)],
                return_ty: number,
            },
        }),
        nota(MirOperand::Temp(MirTempId(1)), vacuum),
    ]);

    let mut structs = radix_mir_clif::StructMeta::default();
    structs.order.insert(definition, vec![field]);
    structs
        .fields
        .insert(definition, [(field, list)].into_iter().collect());
    structs.names.insert(definition, "Samples".to_owned());

    let run = build_and_run_with_structs(
        "boxed-collection-record-round-trip",
        &program,
        &types,
        &mut interner,
        false,
        &structs,
    );
    assert!(
        run.status.success(),
        "exit {:?}: {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "3628800\n1.5\ntrue\n2\n",
        "unboxing the same nominal record must preserve its collection field"
    );
}

/// A `mut` union parameter crosses as a pointer to the caller's union slot (a
/// tagged box): a concrete caller place unboxes its own member carrier on the
/// copy-out after proving the box still holds that member, and a different
/// member written through the parameter is what a union-typed caller place
/// observes afterwards.
#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn mutable_union_parameter_writes_reach_the_caller() {
    let mut types = TypeTable::new();
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let bivalens = MirType::semantic(types.primitive(Primitive::Bool));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let circ_def = DefId(1);
    let sq_def = DefId(2);
    let circ = MirType::semantic(types.intern(Type::Struct(circ_def)));
    let sq = MirType::semantic(types.intern(Type::Struct(sq_def)));
    let figura =
        MirType::semantic(types.intern(Type::Union(vec![circ.semantic_id(), sq.semantic_id()])));
    let mut interner = Interner::new();
    let r = interner.intern("r");
    let s = interner.intern("s");

    let construct_member =
        |def: DefId, field: radix_lexer::Symbol, value: i64, destination: MirPlace| {
            statement(MirStatementKind::Construct {
                destination,
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Struct(def),
                    ty: if def == circ_def { circ } else { sq },
                    fields: MirAggregateFields::Named(vec![MirNamedOperand {
                        name: field,
                        value: MirOperand::Constant(MirConstant::Int(value)),
                    }]),
                },
            })
        };
    // Each callee whole-writes its parameter local: `restat` another record of
    // the member the concrete caller passed, `swap` the other member entirely.
    let write_parameter_local = || {
        assign(
            MirPlace::local(MirLocalId(0)),
            0,
            figura,
            MirValueKind::Operand(MirOperand::Place(MirPlace::temp(MirTempId(0)))),
        )
    };
    let restat = function(
        0,
        vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: figura,
            mode: MirParamMode::MutRef,
            span: span(),
        }],
        vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: figura,
            mutable: true,
            span: span(),
        }],
        vec![temp(0, circ)],
        vec![block(
            0,
            vec![
                construct_member(circ_def, r, 7, MirPlace::temp(MirTempId(0))),
                write_parameter_local(),
            ],
            MirTerminatorKind::Return(None),
        )],
        vacuum,
    );
    let swap = function(
        2,
        vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: figura,
            mode: MirParamMode::MutRef,
            span: span(),
        }],
        vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: figura,
            mutable: true,
            span: span(),
        }],
        vec![temp(0, sq)],
        vec![block(
            0,
            vec![
                construct_member(sq_def, s, 5, MirPlace::temp(MirTempId(0))),
                write_parameter_local(),
            ],
            MirTerminatorKind::Return(None),
        )],
        vacuum,
    );

    let mut circ_r = MirPlace::local(MirLocalId(0));
    circ_r.projections.push(MirProjection::Field(r));
    let incipit = function(
        1,
        vec![],
        vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: circ,
                mutable: true,
                span: span(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: figura,
                mutable: true,
                span: span(),
            },
        ],
        vec![temp(0, circ), temp(1, number), temp(2, bivalens)],
        vec![block(
            0,
            vec![
                construct_member(circ_def, r, 1, MirPlace::local(MirLocalId(0))),
                assign(
                    MirPlace::local(MirLocalId(1)),
                    3,
                    figura,
                    MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
                ),
                statement(MirStatementKind::Call {
                    destination: None,
                    callee: MirCallee::Function(MirFunctionId(0)),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                }),
                assign(
                    MirPlace::temp(MirTempId(1)),
                    4,
                    number,
                    MirValueKind::Operand(MirOperand::Place(circ_r)),
                ),
                nota(MirOperand::Temp(MirTempId(1)), vacuum),
                statement(MirStatementKind::Call {
                    destination: None,
                    callee: MirCallee::Function(MirFunctionId(2)),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                }),
                statement(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(2))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::TypeCheck(MirTypeCheckOp {
                            positive: true,
                            ty: sq,
                        }),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                        return_ty: bivalens,
                    },
                }),
                nota(MirOperand::Temp(MirTempId(2)), vacuum),
            ],
            MirTerminatorKind::Return(None),
        )],
        vacuum,
    );

    let program = MirProgram {
        functions: vec![restat, swap, incipit],
    };
    let mut structs = radix_mir_clif::StructMeta::default();
    structs.order.insert(circ_def, vec![r]);
    structs
        .fields
        .insert(circ_def, [(r, number)].into_iter().collect());
    structs.names.insert(circ_def, "Circ".to_owned());
    structs.order.insert(sq_def, vec![s]);
    structs
        .fields
        .insert(sq_def, [(s, number)].into_iter().collect());
    structs.names.insert(sq_def, "Sq".to_owned());

    let run = build_and_run_with_structs(
        "mutable-union-parameter",
        &program,
        &types,
        &mut interner,
        false,
        &structs,
    );
    assert!(
        run.status.success(),
        "exit {:?}: {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "7\ntrue\n",
        "the concrete place keeps its member carrier and the union place adopts the swapped member"
    );
}

/// A `mut` union parameter that returns another member than the concrete argument
/// passed in traps on the copy-out rather than reinterpreting the payload: `swap`
/// receives the concrete `Circ` place, whole-writes `Sq` through the parameter, and
/// the program fails with the member-change trap instead of printing past the call.
#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn mutable_union_parameter_member_change_traps_on_the_concrete_argument() {
    let mut types = TypeTable::new();
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let circ_def = DefId(1);
    let sq_def = DefId(2);
    let circ = MirType::semantic(types.intern(Type::Struct(circ_def)));
    let sq = MirType::semantic(types.intern(Type::Struct(sq_def)));
    let figura =
        MirType::semantic(types.intern(Type::Union(vec![circ.semantic_id(), sq.semantic_id()])));
    let mut interner = Interner::new();
    let r = interner.intern("r");
    let s = interner.intern("s");
    let swap = function(
        0,
        vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: figura,
            mode: MirParamMode::MutRef,
            span: span(),
        }],
        vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: figura,
            mutable: true,
            span: span(),
        }],
        vec![temp(0, sq)],
        vec![block(
            0,
            vec![
                statement(MirStatementKind::Construct {
                    destination: MirPlace::temp(MirTempId(0)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Struct(sq_def),
                        ty: sq,
                        fields: MirAggregateFields::Named(vec![MirNamedOperand {
                            name: s,
                            value: MirOperand::Constant(MirConstant::Int(5)),
                        }]),
                    },
                }),
                assign(
                    MirPlace::local(MirLocalId(0)),
                    0,
                    figura,
                    MirValueKind::Operand(MirOperand::Place(MirPlace::temp(MirTempId(0)))),
                ),
            ],
            MirTerminatorKind::Return(None),
        )],
        vacuum,
    );
    let incipit = function(
        1,
        vec![],
        vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: circ,
            mutable: true,
            span: span(),
        }],
        vec![],
        vec![block(
            0,
            vec![
                nota(MirOperand::Constant(MirConstant::Int(1)), vacuum),
                statement(MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(0)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Struct(circ_def),
                        ty: circ,
                        fields: MirAggregateFields::Named(vec![MirNamedOperand {
                            name: r,
                            value: MirOperand::Constant(MirConstant::Int(1)),
                        }]),
                    },
                }),
                statement(MirStatementKind::Call {
                    destination: None,
                    callee: MirCallee::Function(MirFunctionId(0)),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                }),
                nota(MirOperand::Constant(MirConstant::Int(2)), vacuum),
            ],
            MirTerminatorKind::Return(None),
        )],
        vacuum,
    );

    let program = MirProgram {
        functions: vec![swap, incipit],
    };
    let mut structs = radix_mir_clif::StructMeta::default();
    structs.order.insert(circ_def, vec![r]);
    structs
        .fields
        .insert(circ_def, [(r, number)].into_iter().collect());
    structs.names.insert(circ_def, "Circ".to_owned());
    structs.order.insert(sq_def, vec![s]);
    structs
        .fields
        .insert(sq_def, [(s, number)].into_iter().collect());
    structs.names.insert(sq_def, "Sq".to_owned());

    let run = build_and_run_with_structs(
        "mut-union-member-change",
        &program,
        &types,
        &mut interner,
        false,
        &structs,
    );
    assert_eq!(
        run.status.code(),
        Some(70),
        "stderr: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(
        String::from_utf8_lossy(&run.stderr).contains(MUT_UNION_MEMBER_CHANGED),
        "stderr: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "1\n",
        "the copy-out traps before anything past the call prints"
    );
}

/// An `est instans` membership test on open data: an instant boxed by conversion answers
/// true, and a boxed text answers false, at both instant target spellings.
#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn instant_type_check_answers_for_boxed_members() {
    let (mut program, mut types) = fixture(vec![], vec![]);
    let instant = MirType::semantic(types.primitive(Primitive::Instant));
    let millis = MirType::semantic(types.intern(Type::SizedInstant(InstansPrecision::Millis)));
    let text = MirType::semantic(types.primitive(Primitive::String));
    let value = MirType::semantic(types.primitive(Primitive::Value));
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let mut interner = Interner::new();
    let wire = interner.intern("2024-06-01T12:00:00Z");

    let entry = &mut program.functions[1];
    entry.locals = [instant, value, boolean, value, boolean]
        .into_iter()
        .enumerate()
        .map(|(id, ty)| MirLocal {
            id: MirLocalId(u32::try_from(id).expect("five local ids fit")),
            name: None,
            ty,
            mutable: false,
            span: span(),
        })
        .collect();
    let convert = |source_ty: MirType, target_ty: MirType, arg: MirOperand, into: u32| {
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(into))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty,
                    target_ty,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![arg],
                return_ty: target_ty,
            },
        })
    };
    let type_check = |target: MirType, arg: MirPlace, into: u32| {
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(into))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::TypeCheck(MirTypeCheckOp {
                    positive: true,
                    ty: target,
                }),
                args: vec![MirOperand::Place(arg)],
                return_ty: boolean,
            },
        })
    };
    let boxed_instant = || MirPlace::local(MirLocalId(1));
    let boxed_text = || MirPlace::local(MirLocalId(3));
    entry.blocks[0].statements.extend([
        convert(
            text,
            instant,
            MirOperand::Constant(MirConstant::String(wire)),
            0,
        ),
        convert(
            instant,
            value,
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            1,
        ),
        type_check(instant, boxed_instant(), 2),
        nota(MirOperand::Place(MirPlace::local(MirLocalId(2))), vacuum),
        convert(
            text,
            value,
            MirOperand::Constant(MirConstant::String(wire)),
            3,
        ),
        type_check(instant, boxed_text(), 4),
        nota(MirOperand::Place(MirPlace::local(MirLocalId(4))), vacuum),
        type_check(millis, boxed_instant(), 2),
        nota(MirOperand::Place(MirPlace::local(MirLocalId(2))), vacuum),
    ]);

    let run = build_and_run("instant-type-check", &program, &types, &mut interner);
    assert!(
        run.status.success(),
        "exit {:?}: {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "3628800\n1.5\ntrue\ntrue\nfalse\ntrue\n",
        "the instant tag is tested: an instant box matches, a text box does not, and precision is erased"
    );
}

/// An untagged tensor-family target is always false for boxed values, but must not hide a
/// neighboring tagged member when a union target also includes one.
#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn boxed_type_check_keeps_tagged_members_alongside_untagged_tensor_family() {
    let (mut program, mut types) = fixture(vec![], vec![]);
    let text = MirType::semantic(types.primitive(Primitive::String));
    let float = types.primitive(Primitive::Float);
    let array = MirType::semantic(types.array(float));
    let extent = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent]));
    let tensor = MirType::semantic(types.intern(Type::Tensor(float, shape)));
    let mixed = MirType::semantic(
        types.intern(Type::Union(vec![text.semantic_id(), tensor.semantic_id()])),
    );
    let value = MirType::semantic(types.primitive(Primitive::Value));
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let mut interner = Interner::new();
    let message = interner.intern("boxed text");

    let entry = &mut program.functions[1];
    entry.locals = [
        array, tensor, value, boolean, boolean, boolean, boolean, value, boolean,
    ]
    .into_iter()
    .enumerate()
    .map(|(id, ty)| MirLocal {
        id: MirLocalId(u32::try_from(id).expect("nine local ids fit")),
        name: None,
        ty,
        mutable: false,
        span: span(),
    })
    .collect();
    let convert = |source_ty, target_ty, argument, destination| {
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(destination))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty,
                    target_ty,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![argument],
                return_ty: target_ty,
            },
        })
    };
    let tensor_value = || MirOperand::Place(MirPlace::local(MirLocalId(2)));
    let text_value = || MirOperand::Place(MirPlace::local(MirLocalId(7)));
    let type_check = |target, positive, operand, into| {
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(into))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::TypeCheck(MirTypeCheckOp {
                    positive,
                    ty: target,
                }),
                args: vec![operand],
                return_ty: boolean,
            },
        })
    };
    let report = |id| nota(MirOperand::Place(MirPlace::local(MirLocalId(id))), vacuum);
    entry.blocks[0].statements.extend([
        statement(MirStatementKind::Construct {
            destination: MirPlace::local(MirLocalId(0)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: array,
                fields: MirAggregateFields::Ordered(vec![
                    MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Float(1.5))),
                    MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Float(2.5))),
                ]),
            },
        }),
        convert(
            array,
            tensor,
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            1,
        ),
        convert(
            tensor,
            value,
            MirOperand::Place(MirPlace::local(MirLocalId(1))),
            2,
        ),
        convert(
            text,
            value,
            MirOperand::Constant(MirConstant::String(message)),
            7,
        ),
        type_check(tensor, true, tensor_value(), 3),
        report(3),
        type_check(tensor, false, tensor_value(), 4),
        report(4),
        type_check(mixed, true, tensor_value(), 5),
        report(5),
        type_check(mixed, false, tensor_value(), 6),
        report(6),
        type_check(mixed, true, text_value(), 8),
        report(8),
    ]);

    let run = build_and_run_emitter(
        "boxed-tensor-family-type-check",
        &program,
        &types,
        &mut interner,
        true,
    );
    assert!(
        run.status.success(),
        "exit {:?}: {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "3628800\n1.5\ntrue\nfalse\ntrue\nfalse\ntrue\ntrue\n",
        "tensor is never a boxed value tag, while the text member of the mixed target still matches"
    );
}

fn projected_list_program(index: i64, proven: bool, integer: bool) -> (MirProgram, TypeTable) {
    let (mut program, mut types) = fixture(vec![], vec![]);
    let element = MirType::semantic(types.primitive(if integer {
        Primitive::Int
    } else {
        Primitive::Float
    }));
    let list = MirType::semantic(types.array(element.semantic_id()));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let (first, second, stored) = if integer {
        (
            MirConstant::Int(-7),
            MirConstant::Int(11),
            MirConstant::Int(-4),
        )
    } else {
        (
            MirConstant::Float(1.5),
            MirConstant::Float(2.5),
            MirConstant::Float(9.25),
        )
    };
    let projection = || {
        let index = MirOperand::Constant(MirConstant::Int(index));
        if proven {
            MirProjection::ProvenIndex(index)
        } else {
            MirProjection::Index(index)
        }
    };
    let cell = || MirPlace {
        base: MirPlaceBase::Temp(MirTempId(1)),
        projections: vec![projection()],
    };
    program.functions[1]
        .temps
        .extend([temp(1, list), temp(2, element)]);
    program.functions[1].blocks[0].statements.extend([
        statement(MirStatementKind::Construct {
            destination: MirPlace::temp(MirTempId(1)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: list,
                fields: MirAggregateFields::Ordered(vec![
                    MirAggregateItem::Operand(MirOperand::Constant(first)),
                    MirAggregateItem::Operand(MirOperand::Constant(second)),
                ]),
            },
        }),
        assign(
            MirPlace::temp(MirTempId(2)),
            10,
            element,
            MirValueKind::Operand(MirOperand::Place(cell())),
        ),
        assign(
            cell(),
            11,
            element,
            MirValueKind::Operand(MirOperand::Constant(stored)),
        ),
        assign(
            MirPlace::temp(MirTempId(2)),
            12,
            element,
            MirValueKind::Operand(MirOperand::Place(cell())),
        ),
        nota(MirOperand::Temp(MirTempId(2)), vacuum),
    ]);
    (program, types)
}

#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn proven_f64_list_reads_and_writes_link_and_run() {
    let (program, types) = projected_list_program(1, true, false);
    let run = build_and_run("proven-f64-list", &program, &types, &mut Interner::new());
    assert!(
        run.status.success(),
        "exit {:?}: {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "3628800\n1.5\ntrue\n9.25\n"
    );
}

#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn proven_i64_list_reads_and_writes_link_and_run() {
    let (program, types) = projected_list_program(1, true, true);
    let run = build_and_run("proven-i64-list", &program, &types, &mut Interner::new());
    assert!(
        run.status.success(),
        "exit {:?}: {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "3628800\n1.5\ntrue\n-4\n"
    );
}

#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn list_index_controls_keep_native_bounds_traps() {
    for (name, index, proven, integer, message) in [
        ("ordinary-f64-negative", -1, false, false, NEGATIVE_INDEX),
        (
            "ordinary-list-out-of-range",
            2,
            false,
            false,
            LIST_INDEX_OUT_OF_BOUNDS,
        ),
        ("ordinary-i64-negative", -1, false, true, NEGATIVE_INDEX),
        (
            "ordinary-i64-out-of-range",
            2,
            false,
            true,
            LIST_INDEX_OUT_OF_BOUNDS,
        ),
    ] {
        let (program, types) = projected_list_program(index, proven, integer);
        let run = build_and_run(name, &program, &types, &mut Interner::new());
        assert_eq!(run.status.code(), Some(70), "{name}");
        assert!(
            String::from_utf8_lossy(&run.stderr).contains(message),
            "{name}: {}",
            String::from_utf8_lossy(&run.stderr)
        );
    }
}

#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn recursive_function_links_and_prints_scalars() {
    let (program, types) = fixture(vec![], vec![]);
    let run = build_and_run("fact", &program, &types, &mut Interner::new());
    assert!(run.status.success(), "exit {:?}", run.status.code());
    assert_eq!(String::from_utf8_lossy(&run.stdout), "3628800\n1.5\ntrue\n");
}

#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn division_by_zero_exits_one_with_a_named_trap() {
    let types = TypeTable::new();
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let (program, _) = fixture(
        vec![assign(
            MirPlace::temp(MirTempId(1)),
            9,
            number,
            binary(
                MirBinOp::Div,
                MirOperand::Constant(MirConstant::Int(7)),
                MirOperand::Temp(MirTempId(2)),
            ),
        )],
        vec![temp(1, number), temp(2, number)],
    );
    // Rebuild against the fixture's own table so the type ids agree.
    let (program, table) = {
        let (_, table) = fixture(vec![], vec![]);
        (program, table)
    };
    let run = build_and_run("divzero", &program, &table, &mut Interner::new());
    assert_eq!(run.status.code(), Some(70));
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "3628800\n1.5\ntrue\n",
        "output before the trap is flushed"
    );
    assert!(
        String::from_utf8_lossy(&run.stderr).contains("integer division failed"),
        "stderr: {}",
        String::from_utf8_lossy(&run.stderr)
    );
}

/// `n ↦ ascii<N> via hex` over a sized or an unbounded integer: the good rows print
/// their zero-padded digits, and a failing source traps with its own identity — a negative
/// source with `ascii_pack_negative_source` (before any width check, as the runner reports
/// it) and a too-wide source with `ascii_pack_width_overflow`.
#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn ascii_pack_failures_keep_their_own_identities() {
    let mut interner = Interner::new();
    let hex = interner.intern("hex");
    for (name, width, positive, failing, fragment) in [
        (
            "int-negative",
            NumericWidth::I64,
            MirConstant::Int(37),
            MirConstant::Int(-5),
            ASCII_PACK_NEGATIVE_SOURCE,
        ),
        (
            "inf-negative",
            NumericWidth::Inf,
            MirConstant::Magnus("37".to_owned()),
            MirConstant::Magnus("-5".to_owned()),
            ASCII_PACK_NEGATIVE_SOURCE,
        ),
        (
            "int-overflow",
            NumericWidth::I64,
            MirConstant::Int(37),
            MirConstant::Int(65_536),
            ASCII_PACK_WIDTH_OVERFLOW,
        ),
    ] {
        let (program, types) = ascii_pack_program(hex, width, positive, failing.clone());
        let run = build_and_run(
            &format!("ascii-pack-{name}"),
            &program,
            &types,
            &mut interner,
        );
        // EX_DATAERR: an unrecovered conversion failure, not a program-logic trap.
        assert_eq!(
            run.status.code(),
            Some(65),
            "{name}: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&run.stdout),
            "ff\n0025\n",
            "{name}: the good rows print before the failing source traps"
        );
        let stderr = String::from_utf8_lossy(&run.stderr);
        assert!(stderr.contains(fragment), "{name}: {stderr}");
    }
}

/// The pack program of [`ascii_pack_failures_keep_their_own_identities`]:
/// `u8 255 ↦ ascii<2>`, a positive source `↦ ascii<4>`, then the failing source.
fn ascii_pack_program(
    hex: radix_lexer::Symbol,
    width: NumericWidth,
    positive: MirConstant,
    failing: MirConstant,
) -> (MirProgram, TypeTable) {
    let mut types = TypeTable::new();
    let source = types.sized_numeric(Primitive::Int, width);
    let byte = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let capacity = |types: &mut TypeTable, width: u64| {
        let index = types.intern_index(radix_types::IndexExpr::Literal(width));
        types.bounded_ascii(index)
    };
    let ascii2 = MirType::semantic(capacity(&mut types, 2));
    let ascii4 = MirType::semantic(capacity(&mut types, 4));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let pack =
        |destination: u32, target: MirType, source: radix_types::TypeId, value: MirConstant| {
            statement(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(MirTempId(destination))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Convert(MirConversion {
                        store: None,
                        flavor: MirConversionFlavor::Runtime,
                        source_ty: MirType::semantic(source),
                        target_ty: target,
                        params: vec![hex],
                        recovery: None,
                        recovery_block: None,
                        struct_defaults: Vec::new(),
                    }),
                    args: vec![MirOperand::Constant(value)],
                    return_ty: target,
                },
            })
        };
    let incipit = function(
        1,
        vec![],
        vec![],
        vec![temp(0, ascii2), temp(1, ascii4), temp(2, ascii4)],
        vec![block(
            0,
            vec![
                pack(0, ascii2, byte, MirConstant::Int(255)),
                nota(MirOperand::Temp(MirTempId(0)), vacuum),
                pack(1, ascii4, source, positive),
                nota(MirOperand::Temp(MirTempId(1)), vacuum),
                pack(2, ascii4, source, failing),
                nota(MirOperand::Temp(MirTempId(2)), vacuum),
            ],
            MirTerminatorKind::Return(None),
        )],
        vacuum,
    );
    (
        MirProgram {
            functions: vec![incipit],
        },
        types,
    )
}

#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn power_of_two_division_preserves_signed_floor_results() {
    let types = TypeTable::new();
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let cases = [
        (MirBinOp::Div, -9, 2, -5),
        (MirBinOp::Mod, -9, 2, 1),
        (MirBinOp::Div, 7, 2, 3),
        (MirBinOp::Mod, 7, 2, 1),
        (MirBinOp::Div, i64::MIN, 2, i64::MIN / 2),
        (MirBinOp::Mod, i64::MIN, 2, 0),
        (MirBinOp::Div, -9, 4, -3),
        (MirBinOp::Mod, -9, 4, 3),
        (MirBinOp::Div, -10, 3, -4),
        (MirBinOp::Mod, -10, 3, 2),
        (MirBinOp::Div, -9, -2, 4),
        (MirBinOp::Mod, -9, -2, -1),
    ];
    let mut tail = Vec::new();
    for (index, &(op, lhs, rhs, _)) in cases.iter().enumerate() {
        let id = u32::try_from(index + 1).expect("fixture index fits u32");
        tail.push(assign(
            MirPlace::temp(MirTempId(id)),
            id,
            number,
            binary(
                op,
                MirOperand::Constant(MirConstant::Int(lhs)),
                MirOperand::Constant(MirConstant::Int(rhs)),
            ),
        ));
        tail.push(nota(MirOperand::Temp(MirTempId(id)), vacuum));
    }
    let temps = (1..=cases.len())
        .map(|id| temp(u32::try_from(id).expect("fixture index fits u32"), number))
        .collect();
    let (program, _) = fixture(tail, temps);
    let (_, table) = fixture(vec![], vec![]);
    let run = build_and_run(
        "power-of-two-division",
        &program,
        &table,
        &mut Interner::new(),
    );
    assert!(
        run.status.success(),
        "exit {:?}: {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );
    let expected = cases
        .iter()
        .fold(String::new(), |mut output, (_, _, _, want)| {
            output.push_str(&want.to_string());
            output.push('\n');
            output
        });
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        format!("3628800\n1.5\ntrue\n{expected}")
    );
}

/// The lowered integer power loop for `(-2).potentia(<exponent>)`: an even
/// exponent squares the signed base into the unsigned result carrier first,
/// the same shape `lower_integer_potentia` emits after the carrier split.
fn integer_power_program(
    exponent: i64,
    width: NumericWidth,
    base_value: i64,
) -> (MirProgram, TypeTable) {
    let mut types = TypeTable::new();
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let result_ty = MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, width)));
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let accumulator = MirLocalId(0);
    let base = MirLocalId(1);
    let count = MirLocalId(2);
    let accumulator_place = MirPlace::local(accumulator);
    let base_place = MirPlace::local(base);
    let count_place = MirPlace::local(count);
    let peel = exponent > 0 && exponent % 2 == 0;
    let start = if peel { exponent / 2 } else { exponent };
    let mut next_value = 0_u32;
    let mut next = || {
        let id = next_value;
        next_value += 1;
        id
    };
    let entry_statements = vec![
        assign(
            accumulator_place.clone(),
            next(),
            result_ty,
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(1))),
        ),
        assign(
            base_place.clone(),
            next(),
            result_ty,
            if exponent == 0 {
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(1)))
            } else if peel {
                binary(
                    MirBinOp::Mul,
                    MirOperand::Constant(MirConstant::Int(base_value)),
                    MirOperand::Constant(MirConstant::Int(base_value)),
                )
            } else {
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(base_value)))
            },
        ),
        assign(
            count_place.clone(),
            next(),
            number,
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(start))),
        ),
    ];
    let loop_check = vec![assign(
        MirPlace::temp(MirTempId(0)),
        next(),
        boolean,
        binary(
            MirBinOp::Gt,
            MirOperand::Place(count_place.clone()),
            MirOperand::Constant(MirConstant::Int(0)),
        ),
    )];
    let body = vec![
        assign(
            MirPlace::temp(MirTempId(1)),
            next(),
            number,
            binary(
                MirBinOp::Mod,
                MirOperand::Place(count_place.clone()),
                MirOperand::Constant(MirConstant::Int(2)),
            ),
        ),
        assign(
            MirPlace::temp(MirTempId(2)),
            next(),
            boolean,
            binary(
                MirBinOp::NotEq,
                MirOperand::Temp(MirTempId(1)),
                MirOperand::Constant(MirConstant::Int(0)),
            ),
        ),
    ];
    let multiply = vec![assign(
        accumulator_place.clone(),
        next(),
        result_ty,
        binary(
            MirBinOp::Mul,
            MirOperand::Place(accumulator_place.clone()),
            MirOperand::Place(base_place.clone()),
        ),
    )];
    let shift = vec![
        assign(
            count_place.clone(),
            next(),
            number,
            binary(
                MirBinOp::Div,
                MirOperand::Place(count_place.clone()),
                MirOperand::Constant(MirConstant::Int(2)),
            ),
        ),
        assign(
            MirPlace::temp(MirTempId(3)),
            next(),
            boolean,
            binary(
                MirBinOp::Gt,
                MirOperand::Place(count_place.clone()),
                MirOperand::Constant(MirConstant::Int(0)),
            ),
        ),
    ];
    let square = vec![assign(
        base_place.clone(),
        next(),
        result_ty,
        binary(
            MirBinOp::Mul,
            MirOperand::Place(base_place.clone()),
            MirOperand::Place(base_place.clone()),
        ),
    )];
    let done = vec![nota(MirOperand::Place(accumulator_place), vacuum)];
    let function = function(
        1,
        vec![],
        vec![
            MirLocal {
                id: accumulator,
                name: None,
                ty: result_ty,
                mutable: true,
                span: span(),
            },
            MirLocal {
                id: base,
                name: None,
                ty: result_ty,
                mutable: true,
                span: span(),
            },
            MirLocal {
                id: count,
                name: None,
                ty: number,
                mutable: true,
                span: span(),
            },
        ],
        vec![
            temp(0, boolean),
            temp(1, number),
            temp(2, boolean),
            temp(3, boolean),
        ],
        vec![
            block(0, entry_statements, MirTerminatorKind::Goto(MirBlockId(1))),
            block(
                1,
                loop_check,
                MirTerminatorKind::Branch {
                    condition: MirOperand::Temp(MirTempId(0)),
                    then_block: MirBlockId(2),
                    else_block: MirBlockId(6),
                },
            ),
            block(
                2,
                body,
                MirTerminatorKind::Branch {
                    condition: MirOperand::Temp(MirTempId(2)),
                    then_block: MirBlockId(3),
                    else_block: MirBlockId(4),
                },
            ),
            block(3, multiply, MirTerminatorKind::Goto(MirBlockId(4))),
            block(
                4,
                shift,
                MirTerminatorKind::Branch {
                    condition: MirOperand::Temp(MirTempId(3)),
                    then_block: MirBlockId(5),
                    else_block: MirBlockId(1),
                },
            ),
            block(5, square, MirTerminatorKind::Goto(MirBlockId(1))),
            block(6, done, MirTerminatorKind::Return(None)),
        ],
        vacuum,
    );
    (
        MirProgram {
            functions: vec![function],
        },
        types,
    )
}

#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn integer_power_over_a_negative_base_keeps_the_sign_and_the_exact_result() {
    let cases = [
        (0, NumericWidth::U8, -2, "1\n"),
        (2, NumericWidth::U64, -2, "4\n"),
        (3, NumericWidth::I64, -2, "-8\n"),
        (4, NumericWidth::U64, -2, "16\n"),
        (6, NumericWidth::U64, -2, "64\n"),
        // The even-power result fits u64 but not i64, so repeated squaring must keep the exact
        // intermediate wide until the typed unsigned store.
        (
            2,
            NumericWidth::U64,
            -3_037_000_500,
            "9223372037000250000\n",
        ),
    ];
    for (exponent, width, base, expected) in cases {
        let (program, types) = integer_power_program(exponent, width, base);
        let run = build_and_run("integer-power", &program, &types, &mut Interner::new());
        assert!(
            run.status.success(),
            "exponent {exponent}: exit {:?}: {}",
            run.status.code(),
            String::from_utf8_lossy(&run.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&run.stdout),
            expected,
            "exponent {exponent}"
        );
    }
}

#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn modular_division_keeps_exact_integer_result_until_store() {
    let (mut program, mut types) = fixture(vec![], vec![]);
    let modular = MirType::semantic(types.intern(Type::ModularWord(NumericWidth::I8)));
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let entry = &mut program.functions[1];
    entry.temps.extend([
        temp(1, modular),
        temp(2, modular),
        temp(3, number),
        temp(4, modular),
        temp(5, number),
        temp(6, number),
    ]);
    entry.blocks[0].statements.extend([
        assign(
            MirPlace::temp(MirTempId(1)),
            10,
            modular,
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(-128))),
        ),
        assign(
            MirPlace::temp(MirTempId(2)),
            11,
            modular,
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(-1))),
        ),
        assign(
            MirPlace::temp(MirTempId(3)),
            12,
            number,
            binary(
                MirBinOp::Div,
                MirOperand::Temp(MirTempId(1)),
                MirOperand::Temp(MirTempId(2)),
            ),
        ),
        nota(MirOperand::Temp(MirTempId(3)), vacuum),
        assign(
            MirPlace::temp(MirTempId(4)),
            13,
            modular,
            binary(
                MirBinOp::Div,
                MirOperand::Temp(MirTempId(1)),
                MirOperand::Temp(MirTempId(2)),
            ),
        ),
        nota(MirOperand::Temp(MirTempId(4)), vacuum),
        assign(
            MirPlace::temp(MirTempId(5)),
            14,
            number,
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(128))),
        ),
        assign(
            MirPlace::temp(MirTempId(6)),
            15,
            number,
            binary(
                MirBinOp::Div,
                MirOperand::Temp(MirTempId(1)),
                MirOperand::Temp(MirTempId(5)),
            ),
        ),
        nota(MirOperand::Temp(MirTempId(6)), vacuum),
    ]);

    let run = build_and_run(
        "modular-exact-division",
        &program,
        &types,
        &mut Interner::new(),
    );
    assert!(
        run.status.success(),
        "exit {:?}: {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "3628800\n1.5\ntrue\n128\n-128\n-1\n"
    );
}

/// Intermediates are exact in `[-2^63, 2^64 - 1]`: `max + 1` prints, adding
/// `max` reaches the top of the range, the squared product goes through the
/// runtime, `/ 3` and `% 7` through the runtime division, and a product past the
/// range ends the run with the runner's wording.
#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn exact_intermediates_pass_the_i64_carrier() {
    let types = TypeTable::new();
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let (_, table) = fixture(vec![], vec![]);
    let max = || MirOperand::Constant(MirConstant::Int(i64::MAX));
    let int = |value: i64| MirOperand::Constant(MirConstant::Int(value));
    let wide = |temp: u32| MirOperand::Temp(MirTempId(temp));
    let compute = |target: u32, id: u32, op: MirBinOp, lhs: MirOperand, rhs: MirOperand| {
        assign(
            MirPlace::temp(MirTempId(target)),
            id,
            number,
            binary(op, lhs, rhs),
        )
    };
    let tail = vec![
        compute(1, 10, MirBinOp::Add, max(), int(1)),
        nota(wide(1), vacuum),
        compute(2, 11, MirBinOp::Add, wide(1), max()),
        nota(wide(2), vacuum),
        compute(3, 12, MirBinOp::Div, wide(2), int(3)),
        nota(wide(3), vacuum),
        compute(4, 13, MirBinOp::Mod, wide(2), int(7)),
        nota(wide(4), vacuum),
        compute(5, 14, MirBinOp::Sub, wide(1), int(1)),
        nota(wide(5), vacuum),
        compute(6, 15, MirBinOp::Mul, wide(2), wide(2)),
        nota(wide(6), vacuum),
    ];
    let temps = (1..=6).map(|id| temp(id, number)).collect();
    let (program, _) = fixture(tail, temps);
    let run = build_and_run(
        "exact-intermediates",
        &program,
        &table,
        &mut Interner::new(),
    );
    let stdout = String::from_utf8_lossy(&run.stdout).into_owned();
    assert_eq!(
        stdout,
        "3628800\n1.5\ntrue\n9223372036854775808\n18446744073709551615\n6148914691236517205\n1\n9223372036854775807\n",
        "stderr: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(run.status.code(), Some(70));
    assert!(
        String::from_utf8_lossy(&run.stderr).contains("integer overflow"),
        "stderr: {}",
        String::from_utf8_lossy(&run.stderr)
    );
}

/// A `d64` computes exactly until a store: a product keeps its sixteen fraction
/// digits, a quotient rounds half-even at the larger operand scale, and a
/// comparison with a whole number scales the integer.
#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn decimals_compute_exactly_and_print_shortest() {
    let (_, mut table) = fixture(vec![], vec![]);
    let d64 =
        MirType::semantic(table.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::D64)));
    let bivalens = MirType::semantic(table.primitive(Primitive::Bool));
    let vacuum = MirType::semantic(table.primitive(Primitive::Void));
    let carrier = |value: i64| MirOperand::Constant(MirConstant::Int(value));
    let wide = |temp: u32| MirOperand::Temp(MirTempId(temp));
    let tail = vec![
        // 4.2 and 0.1 as scale-8 carriers.
        assign(
            MirPlace::temp(MirTempId(1)),
            10,
            d64,
            MirValueKind::Operand(carrier(420_000_000)),
        ),
        assign(
            MirPlace::temp(MirTempId(2)),
            11,
            d64,
            MirValueKind::Operand(carrier(10_000_000)),
        ),
        assign(
            MirPlace::temp(MirTempId(3)),
            12,
            d64,
            binary(MirBinOp::Mul, wide(1), wide(2)),
        ),
        nota(wide(3), vacuum),
        assign(
            MirPlace::temp(MirTempId(4)),
            13,
            d64,
            binary(MirBinOp::Div, wide(1), wide(2)),
        ),
        nota(wide(4), vacuum),
        assign(
            MirPlace::temp(MirTempId(5)),
            14,
            d64,
            binary(MirBinOp::Sub, wide(2), wide(1)),
        ),
        nota(wide(5), vacuum),
        assign(
            MirPlace::temp(MirTempId(6)),
            15,
            bivalens,
            binary(MirBinOp::Gt, wide(1), carrier(4)),
        ),
        nota(wide(6), vacuum),
    ];
    let temps = vec![
        temp(1, d64),
        temp(2, d64),
        temp(3, d64),
        temp(4, d64),
        temp(5, d64),
        temp(6, bivalens),
    ];
    let (program, _) = fixture(tail, temps);
    let run = build_and_run("decimals", &program, &table, &mut Interner::new());
    let stdout = String::from_utf8_lossy(&run.stdout).into_owned();
    assert_eq!(
        stdout,
        "3628800\n1.5\ntrue\n0.42\n42\n-4.1\ntrue\n",
        "stderr: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(run.status.code(), Some(0));
}

/// Decimal methods use exact values, including adjacent carriers that a
/// binary float cannot distinguish and intermediates finer than scale 8.
#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
#[allow(clippy::too_many_lines)] // one native MIR fixture exercises the decimal method family
fn decimal_methods_preserve_exact_handles() {
    let (_, mut table) = fixture(vec![], vec![]);
    let decimal = table.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::D64));
    let d64 = MirType::semantic(decimal);
    let list = MirType::semantic(table.intern(Type::Array(decimal)));
    let vacuum = MirType::semantic(table.primitive(Primitive::Void));
    let value = |id| MirOperand::Temp(MirTempId(id));
    let carrier = |bits| MirOperand::Constant(MirConstant::Int(bits));
    let method = |id, op, args| {
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(id))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(op),
                args,
                return_ty: d64,
            },
        })
    };
    let mut tail = Vec::new();
    for (id, bits) in [
        (1, 150_000_000),
        (2, -225_000_000),
        (3, 0),
        (16, i64::MAX),
        (17, i64::MAX - 1),
        (20, i64::MIN),
        (22, 1),
        (23, 50_000_000),
    ] {
        tail.push(assign(
            MirPlace::temp(MirTempId(id)),
            id,
            d64,
            MirValueKind::Operand(carrier(bits)),
        ));
    }
    for (id, op, args) in [
        (4, MirCollectionOp::Minimum, vec![value(1), value(2)]),
        (5, MirCollectionOp::Maximum, vec![value(1), value(2)]),
        (6, MirCollectionOp::Absolute, vec![value(2)]),
        (7, MirCollectionOp::Signum, vec![value(2)]),
        (8, MirCollectionOp::Signum, vec![value(1)]),
        (9, MirCollectionOp::Signum, vec![value(3)]),
        (
            10,
            MirCollectionOp::Maximum,
            vec![value(1), carrier(200_000_000)],
        ),
        (
            11,
            MirCollectionOp::Minimum,
            vec![value(1), carrier(100_000_000)],
        ),
    ] {
        tail.push(method(id, op, args));
        tail.push(nota(value(id), vacuum));
    }
    for (list_id, sum_id, items) in [
        (
            12,
            13,
            vec![
                carrier(10_000_000),
                carrier(20_000_000),
                carrier(30_000_000),
            ],
        ),
        (14, 15, vec![]),
    ] {
        tail.push(statement(MirStatementKind::Construct {
            destination: MirPlace::temp(MirTempId(list_id)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: list,
                fields: MirAggregateFields::Ordered(
                    items.into_iter().map(MirAggregateItem::Operand).collect(),
                ),
            },
        }));
        tail.push(method(sum_id, MirCollectionOp::Sum, vec![value(list_id)]));
        tail.push(nota(value(sum_id), vacuum));
    }
    for (id, op, args) in [
        (18, MirCollectionOp::Minimum, vec![value(16), value(17)]),
        (19, MirCollectionOp::Maximum, vec![value(17), value(16)]),
        (21, MirCollectionOp::Absolute, vec![value(20)]),
    ] {
        tail.push(method(id, op, args));
        tail.push(nota(value(id), vacuum));
    }
    tail.push(assign(
        MirPlace::temp(MirTempId(24)),
        24,
        d64,
        binary(MirBinOp::Mul, value(22), value(23)),
    ));
    tail.push(assign(
        MirPlace::temp(MirTempId(25)),
        25,
        d64,
        MirValueKind::Unary {
            op: MirUnOp::Neg,
            operand: value(24),
        },
    ));
    for (id, op, args) in [
        (26, MirCollectionOp::Maximum, vec![value(24), value(3)]),
        (27, MirCollectionOp::Signum, vec![value(24)]),
        (28, MirCollectionOp::Absolute, vec![value(25)]),
    ] {
        tail.push(method(id, op, args));
        tail.push(nota(value(id), vacuum));
    }
    let temps = (1..=28)
        .map(|id| temp(id, if matches!(id, 12 | 14) { list } else { d64 }))
        .collect();
    let (program, _) = fixture(tail, temps);
    let run = build_and_run("decimal-methods", &program, &table, &mut Interner::new());
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        concat!(
            "3628800\n1.5\ntrue\n",
            "-2.25\n1.5\n2.25\n-1\n1\n0\n2\n1\n0.6\n0\n",
            "92233720368.54775806\n92233720368.54775807\n92233720368.54775808\n",
            "0.000000005\n1\n0.000000005\n",
        ),
        "stderr: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(run.status.code(), Some(0));
}

/// The public clif lane serves a native clock leaf end to end: `SermoOpen` on
/// `tempus:monotonicum`, a materializing `number` conversion, then a
/// comparison against zero. A monotonic reading counts from the clock's first
/// use, so it is never negative (and may be exactly 0); a faulted leaf or a
/// missed route answers the recovery `-1` and the comparison is honestly `false`.
#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn sermo_clock_leaf_materializes_and_prints() {
    let (_, mut table) = fixture(vec![], vec![]);
    let handle = MirType::semantic(table.intern(Type::Struct(DefId(1))));
    let number = MirType::semantic(table.primitive(Primitive::Int));
    let bivalens = MirType::semantic(table.primitive(Primitive::Bool));
    let vacuum = MirType::semantic(table.primitive(Primitive::Void));
    let mut interner = Interner::new();
    let route = interner.intern("tempus:monotonicum");
    let tail = vec![
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(1))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::ChannelOpen,
                args: vec![MirOperand::Constant(MirConstant::String(route))],
                return_ty: handle,
            },
        }),
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(2))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: handle,
                    target_ty: number,
                    params: vec![],
                    recovery: Some(MirOperand::Constant(MirConstant::Int(-1))),
                    recovery_block: None,
                    struct_defaults: vec![],
                }),
                args: vec![MirOperand::Temp(MirTempId(1))],
                return_ty: number,
            },
        }),
        assign(
            MirPlace::temp(MirTempId(3)),
            10,
            bivalens,
            binary(
                MirBinOp::GtEq,
                MirOperand::Temp(MirTempId(2)),
                MirOperand::Constant(MirConstant::Int(0)),
            ),
        ),
        nota(MirOperand::Temp(MirTempId(3)), vacuum),
    ];
    let extra_temps = vec![temp(1, handle), temp(2, number), temp(3, bivalens)];
    let (program, _) = fixture(tail, extra_temps);
    let run = build_and_run("sermo-clock", &program, &table, &mut interner);
    assert!(run.status.success(), "exit {:?}", run.status.code());
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "3628800\n1.5\ntrue\ntrue\n",
        "stderr: {}",
        String::from_utf8_lossy(&run.stderr)
    );
}

/// A leaf fault under a `⊥` recovery answers the recovery value, for every
/// materialization target: `tempus:dormiet` with a negative sleeper faults,
/// and the `bivalens` conversion's recovery crosses as the answer.
#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn sermo_fault_answers_the_bool_recovery() {
    let (_, mut table) = fixture(vec![], vec![]);
    let handle = MirType::semantic(table.intern(Type::Struct(DefId(1))));
    let bivalens = MirType::semantic(table.primitive(Primitive::Bool));
    let vacuum = MirType::semantic(table.primitive(Primitive::Void));
    let mut interner = Interner::new();
    let route = interner.intern("tempus:dormiet");
    let tail = vec![
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(1))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::ChannelOpen,
                args: vec![MirOperand::Constant(MirConstant::String(route))],
                return_ty: handle,
            },
        }),
        statement(MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::ChannelSetOpener,
                args: vec![
                    MirOperand::Temp(MirTempId(1)),
                    MirOperand::Constant(MirConstant::Int(-1)),
                ],
                return_ty: vacuum,
            },
        }),
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(2))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: handle,
                    target_ty: bivalens,
                    params: vec![],
                    recovery: Some(MirOperand::Constant(MirConstant::Bool(true))),
                    recovery_block: None,
                    struct_defaults: vec![],
                }),
                args: vec![MirOperand::Temp(MirTempId(1))],
                return_ty: bivalens,
            },
        }),
        nota(MirOperand::Temp(MirTempId(2)), vacuum),
    ];
    let extra_temps = vec![temp(1, handle), temp(2, bivalens)];
    let (program, _) = fixture(tail, extra_temps);
    let run = build_and_run("sermo-bool-recovery", &program, &table, &mut interner);
    assert!(run.status.success(), "exit {:?}", run.status.code());
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "3628800\n1.5\ntrue\ntrue\n",
        "stderr: {}",
        String::from_utf8_lossy(&run.stderr)
    );
}

/// A call-containing recovery lives in a detached MIR region and must run
/// only after the conversation materialization reports a fault.
#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn sermo_fault_runs_deferred_bool_recovery_region() {
    let (mut program, mut table) = fixture(vec![], vec![]);
    let handle = MirType::semantic(table.intern(Type::Struct(DefId(1))));
    let bivalens = MirType::semantic(table.primitive(Primitive::Bool));
    let vacuum = MirType::semantic(table.primitive(Primitive::Void));
    let mut interner = Interner::new();
    let route = interner.intern("tempus:dormiet");
    let main = function(
        1,
        vec![],
        vec![],
        vec![temp(1, handle), temp(2, bivalens), temp(3, bivalens)],
        vec![
            block(
                0,
                vec![
                    statement(MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(MirTempId(1))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::ChannelOpen,
                            args: vec![MirOperand::Constant(MirConstant::String(route))],
                            return_ty: handle,
                        },
                    }),
                    statement(MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::ChannelSetOpener,
                            args: vec![
                                MirOperand::Temp(MirTempId(1)),
                                MirOperand::Constant(MirConstant::Int(-1)),
                            ],
                            return_ty: vacuum,
                        },
                    }),
                    statement(MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(MirTempId(2))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Convert(MirConversion {
                                store: None,
                                flavor: MirConversionFlavor::Runtime,
                                source_ty: handle,
                                target_ty: bivalens,
                                params: vec![],
                                recovery: Some(MirOperand::Temp(MirTempId(3))),
                                recovery_block: None,
                                struct_defaults: vec![],
                            }),
                            args: vec![MirOperand::Temp(MirTempId(1))],
                            return_ty: bivalens,
                        },
                    }),
                ],
                MirTerminatorKind::Goto(MirBlockId(2)),
            ),
            block(
                1,
                vec![
                    statement(MirStatementKind::Call {
                        destination: Some(MirPlace::temp(MirTempId(3))),
                        callee: MirCallee::Function(MirFunctionId(2)),
                        args: vec![],
                    }),
                    assign(
                        MirPlace::temp(MirTempId(2)),
                        0,
                        bivalens,
                        MirValueKind::Operand(MirOperand::Temp(MirTempId(3))),
                    ),
                ],
                MirTerminatorKind::Goto(MirBlockId(2)),
            ),
            block(
                2,
                vec![nota(MirOperand::Temp(MirTempId(2)), vacuum)],
                MirTerminatorKind::Return(None),
            ),
        ],
        vacuum,
    );
    let fallback = function(
        2,
        vec![],
        vec![],
        vec![],
        vec![block(
            0,
            vec![],
            MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Bool(true)))),
        )],
        bivalens,
    );
    program.functions[1] = main;
    program.functions.push(fallback);

    let run = build_and_run(
        "sermo-deferred-bool-recovery",
        &program,
        &table,
        &mut interner,
    );
    assert!(
        run.status.success(),
        "exit {:?}; stderr: {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run.stdout), "true\n");
}

/// The same fault under a `text` conversion answers the recovery text:
/// before the recovery operand crossed, the runtime answered an empty text.
#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn sermo_fault_answers_the_text_recovery() {
    let (_, mut table) = fixture(vec![], vec![]);
    let handle = MirType::semantic(table.intern(Type::Struct(DefId(1))));
    let text = MirType::semantic(table.primitive(Primitive::String));
    let vacuum = MirType::semantic(table.primitive(Primitive::Void));
    let mut interner = Interner::new();
    let route = interner.intern("tempus:dormiet");
    let recovery = interner.intern("substitutus");
    let tail = vec![
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(1))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::ChannelOpen,
                args: vec![MirOperand::Constant(MirConstant::String(route))],
                return_ty: handle,
            },
        }),
        statement(MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::ChannelSetOpener,
                args: vec![
                    MirOperand::Temp(MirTempId(1)),
                    MirOperand::Constant(MirConstant::Int(-1)),
                ],
                return_ty: vacuum,
            },
        }),
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(2))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: handle,
                    target_ty: text,
                    params: vec![],
                    recovery: Some(MirOperand::Constant(MirConstant::String(recovery))),
                    recovery_block: None,
                    struct_defaults: vec![],
                }),
                args: vec![MirOperand::Temp(MirTempId(1))],
                return_ty: text,
            },
        }),
        nota(MirOperand::Temp(MirTempId(2)), vacuum),
    ];
    let extra_temps = vec![temp(1, handle), temp(2, text)];
    let (program, _) = fixture(tail, extra_temps);
    let run = build_and_run("sermo-text-recovery", &program, &table, &mut interner);
    assert!(run.status.success(), "exit {:?}", run.status.code());
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "3628800\n1.5\ntrue\nsubstitutus\n",
        "stderr: {}",
        String::from_utf8_lossy(&run.stderr)
    );
}

/// One rank-one f64 tensor program: create by fill, lift-multiply by a scalar,
/// then compute and print both sum and mean. The MIR mirrors what package
/// lowering emits for a small `tf64[4]` program.
fn tensor_lift_program(types: &mut TypeTable) -> (MirProgram, TypeTable) {
    let float_id = types.primitive(Primitive::Float);
    let integer_id = types.primitive(Primitive::Int);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(4));
    let tensor_id = types.intern(Type::Tensor(float_id, extent));
    let shape_list_id = types.array(integer_id);
    let tensor = MirType::semantic(tensor_id);
    let shape_list = MirType::semantic(shape_list_id);
    let float = MirType::semantic(float_id);
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));

    let construct = |place: MirPlace, aggregate: MirAggregate| {
        statement(MirStatementKind::Construct {
            destination: place,
            aggregate,
        })
    };
    let call = |destination: Option<MirPlace>,
                intrinsic: MirIntrinsic,
                args: Vec<MirOperand>,
                return_ty: MirType| {
        statement(MirStatementKind::RuntimeCall {
            destination,
            call: MirRuntimeCall {
                intrinsic,
                args,
                return_ty,
            },
        })
    };
    let incipit = function(
        1,
        vec![],
        vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: tensor,
                mutable: false,
                span: span(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: shape_list,
                mutable: false,
                span: span(),
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: float,
                mutable: false,
                span: span(),
            },
        ],
        vec![],
        vec![block(
            0,
            vec![
                construct(
                    MirPlace::local(MirLocalId(0)),
                    MirAggregate {
                        kind: MirAggregateKind::Tensor,
                        ty: tensor,
                        fields: MirAggregateFields::Ordered(Vec::new()),
                    },
                ),
                construct(
                    MirPlace::local(MirLocalId(1)),
                    MirAggregate {
                        kind: MirAggregateKind::Array,
                        ty: shape_list,
                        fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                            MirOperand::Constant(MirConstant::Int(4)),
                        )]),
                    },
                ),
                assign(
                    MirPlace::local(MirLocalId(2)),
                    0,
                    float,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(3.0))),
                ),
                call(
                    Some(MirPlace::local(MirLocalId(0))),
                    MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
                    vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Place(MirPlace::local(MirLocalId(2))),
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    ],
                    tensor,
                ),
                call(
                    Some(MirPlace::local(MirLocalId(0))),
                    MirIntrinsic::TensorLift(MirLiftOp::Mul),
                    vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Place(MirPlace::local(MirLocalId(2))),
                    ],
                    tensor,
                ),
                call(
                    Some(MirPlace::local(MirLocalId(2))),
                    MirIntrinsic::Collection(MirCollectionOp::Sum),
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    float,
                ),
                nota(MirOperand::Place(MirPlace::local(MirLocalId(2))), vacuum),
                call(
                    Some(MirPlace::local(MirLocalId(2))),
                    MirIntrinsic::Collection(MirCollectionOp::TensorMean),
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    float,
                ),
                nota(MirOperand::Place(MirPlace::local(MirLocalId(2))), vacuum),
            ],
            MirTerminatorKind::Return(None),
        )],
        vacuum,
    );
    (
        MirProgram {
            functions: vec![incipit],
        },
        take_table(types),
    )
}

/// The `TypeTable` is built by value in fixtures; hand it back unchanged.
fn take_table(types: &TypeTable) -> TypeTable {
    types.clone()
}

/// One create followed by many bound fills: create a rank-one tensor, keep the
/// first bound fill's result live in a slot across seventy further bound fills
/// (each registering a fresh tensor, past the registry's collect floor of 64
/// registrations), then read that first result back. Every bound fill registers,
/// so a collection can run inside one of these calls: the fill call must publish
/// the function's tensor roots first, or that collection frees the still-live
/// first result and the closing read traps with `clif tensor handle`.
fn repeated_bound_fill_program(types: &mut TypeTable) -> (MirProgram, TypeTable) {
    let float_id = types.primitive(Primitive::Float);
    let integer_id = types.primitive(Primitive::Int);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(1));
    let tensor_id = types.intern(Type::Tensor(float_id, extent));
    let shape_list_id = types.array(integer_id);
    let tensor = MirType::semantic(tensor_id);
    let shape_list = MirType::semantic(shape_list_id);
    let float = MirType::semantic(float_id);
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));

    let construct = |place: MirPlace, aggregate: MirAggregate| {
        statement(MirStatementKind::Construct {
            destination: place,
            aggregate,
        })
    };
    let call = |destination: Option<MirPlace>,
                intrinsic: MirIntrinsic,
                args: Vec<MirOperand>,
                return_ty: MirType| {
        statement(MirStatementKind::RuntimeCall {
            destination,
            call: MirRuntimeCall {
                intrinsic,
                args,
                return_ty,
            },
        })
    };
    let plain_local = |id: u32, ty: MirType| MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: false,
        span: span(),
    };

    let mut statements = vec![
        construct(
            MirPlace::local(MirLocalId(0)),
            MirAggregate {
                kind: MirAggregateKind::Tensor,
                ty: tensor,
                fields: MirAggregateFields::Ordered(Vec::new()),
            },
        ),
        construct(
            MirPlace::local(MirLocalId(3)),
            MirAggregate {
                kind: MirAggregateKind::Array,
                ty: shape_list,
                fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                    MirOperand::Constant(MirConstant::Int(1)),
                )]),
            },
        ),
        assign(
            MirPlace::local(MirLocalId(4)),
            0,
            float,
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(3.0))),
        ),
        call(
            Some(MirPlace::local(MirLocalId(0))),
            MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Place(MirPlace::local(MirLocalId(4))),
                MirOperand::Place(MirPlace::local(MirLocalId(3))),
            ],
            tensor,
        ),
        call(
            Some(MirPlace::local(MirLocalId(1))),
            MirIntrinsic::Collection(MirCollectionOp::TensorFill),
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Place(MirPlace::local(MirLocalId(4))),
            ],
            tensor,
        ),
    ];
    // Seventy further bound fills cross the collect floor of 64 registrations
    // mid-loop, so a collection runs inside one of these calls.
    for _ in 0..70 {
        statements.push(call(
            Some(MirPlace::local(MirLocalId(2))),
            MirIntrinsic::Collection(MirCollectionOp::TensorFill),
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Place(MirPlace::local(MirLocalId(4))),
            ],
            tensor,
        ));
    }
    statements.push(call(
        Some(MirPlace::local(MirLocalId(5))),
        MirIntrinsic::Collection(MirCollectionOp::TensorMean),
        vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
        float,
    ));
    statements.push(nota(
        MirOperand::Place(MirPlace::local(MirLocalId(5))),
        vacuum,
    ));

    let incipit = function(
        1,
        vec![],
        vec![
            plain_local(0, tensor),
            plain_local(1, tensor),
            plain_local(2, tensor),
            plain_local(3, shape_list),
            plain_local(4, float),
            plain_local(5, float),
        ],
        vec![],
        vec![block(0, statements, MirTerminatorKind::Return(None))],
        vacuum,
    );
    (
        MirProgram {
            functions: vec![incipit],
        },
        take_table(types),
    )
}

/// The host-tensor route runs the tensor program against the archive's own
/// registry and arithmetic: 4 elements of 3.0, lifted by the scalar 3.0, sum
/// to 36 and mean to 9.
#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn host_tensor_object_runs_lift_sum_and_mean() {
    let mut types = TypeTable::new();
    let (program, types) = tensor_lift_program(&mut types);
    let mut interner = Interner::new();
    let output = build_and_run_emitter("tensor-lift", &program, &types, &mut interner, true);
    assert!(output.status.success(), "tensor program failed: {output:?}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert_eq!(stdout.trim(), "36.0\n9.0", "sum and mean of four 9.0 cells");
}

/// A bound fill registers a fresh tensor, so its call can trigger the
/// registry's collection: lowering must publish the function's tensor roots
/// before the fill call, or a collection inside a later fill frees the
/// still-live first fill result and the closing mean read traps with
/// `clif tensor handle`. The mean of the first fill's single 3.0 cell is 3.0.
#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn repeated_bound_fills_keep_the_first_result_live_across_collection() {
    let mut types = TypeTable::new();
    let (program, types) = repeated_bound_fill_program(&mut types);
    let mut interner = Interner::new();
    let output =
        build_and_run_emitter("tensor-fill-collect", &program, &types, &mut interner, true);
    assert!(
        output.status.success(),
        "bound fill collection freed a live tensor: {}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert_eq!(stdout.trim(), "3.0", "mean of the first bound fill result");
}

/// The route-emitted object imports the tensor ABI and the frame protocol by
/// name: the linked archive serves exactly those entries. (`emit_program` is
/// the fixture boundary and does not classify; route-versus-no-route
/// classification is proven by the capability tests.)
#[test]
fn host_tensor_object_imports_the_tensor_abi() {
    let mut types = TypeTable::new();
    let (program, types) = tensor_lift_program(&mut types);
    let interner = Interner::new();
    let (program, types, interner) =
        console_fixture_test::finish(&program, &types, &interner, true);
    let route = radix_mir_clif::capability::DeviceRoute::default();
    let object = radix_mir_clif::emit_program_with_device(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(1)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &radix_mir_clif::StructMeta::default(),
        Some(&route),
    )
    .expect("route emission admits the tensor program");
    for symbol in [
        "__faber_clif_v1_tensor_create",
        "__faber_clif_v1_tensor_lift",
        "__faber_clif_v1_tensor_sum",
        "__faber_clif_v1_tensor_mean",
        "__faber_clif_v1_frame_enter",
        "__faber_clif_v1_frame_leave",
    ] {
        assert!(
            object
                .bytes
                .windows(symbol.len())
                .any(|window| window == symbol.as_bytes()),
            "object must import {symbol}"
        );
    }
}

/// Dense tensor output uses the existing flat-list ABI, retaining the declared element tag.
/// Exercise the linked archive as well as the JIT device bridge covered by the corpus cases.
#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn host_tensor_object_prints_dense_cells() {
    for (name, element, fill, expected) in [
        (
            "f32",
            Type::SizedNumeric(Primitive::Float, NumericWidth::F32),
            MirConstant::Float(0.1),
            "[0.1, 0.1, 0.1, 0.1]\n",
        ),
        (
            "i32",
            Type::SizedNumeric(Primitive::Int, NumericWidth::I32),
            MirConstant::Int(-7),
            "[-7, -7, -7, -7]\n",
        ),
        (
            "bool",
            Type::Primitive(Primitive::Bool),
            MirConstant::Bool(true),
            "[true, true, true, true]\n",
        ),
    ] {
        let mut types = TypeTable::new();
        let element = types.intern(element);
        let axes = [2, 2].map(|n| types.intern_index(radix_types::IndexExpr::Literal(n)));
        let shape = types.intern_index(radix_types::IndexExpr::Tuple(axes.to_vec()));
        let tensor = MirType::semantic(types.intern(Type::Tensor(element, shape)));
        let shape_list = MirType::semantic(types.array(types.primitive(Primitive::Int)));
        let element = MirType::semantic(element);
        let unit = MirType::semantic(types.primitive(Primitive::Void));
        let place = |id| MirPlace::local(MirLocalId(id));
        let construct = |id, ty, kind, items| {
            statement(MirStatementKind::Construct {
                destination: place(id),
                aggregate: MirAggregate {
                    kind,
                    ty,
                    fields: MirAggregateFields::Ordered(items),
                },
            })
        };
        let statements = vec![
            construct(0, tensor, MirAggregateKind::Tensor, vec![]),
            construct(
                1,
                shape_list,
                MirAggregateKind::Array,
                vec![
                    MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(2))),
                    MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(2))),
                ],
            ),
            assign(
                place(2),
                0,
                element,
                MirValueKind::Operand(MirOperand::Constant(fill)),
            ),
            statement(MirStatementKind::RuntimeCall {
                destination: Some(place(0)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
                    args: vec![
                        MirOperand::Place(place(0)),
                        MirOperand::Place(place(2)),
                        MirOperand::Place(place(1)),
                    ],
                    return_ty: tensor,
                },
            }),
            nota(MirOperand::Place(place(0)), unit),
        ];
        let locals = [tensor, shape_list, element]
            .into_iter()
            .zip(0..)
            .map(|(ty, id)| MirLocal {
                id: MirLocalId(id),
                name: None,
                ty,
                mutable: false,
                span: span(),
            })
            .collect();
        let program = MirProgram {
            functions: vec![function(
                1,
                vec![],
                locals,
                vec![],
                vec![block(0, statements, MirTerminatorKind::Return(None))],
                unit,
            )],
        };
        let output = build_and_run_emitter(name, &program, &types, &mut Interner::new(), true);
        assert!(output.status.success(), "{name}: {output:?}");
        assert_eq!(String::from_utf8_lossy(&output.stdout), expected, "{name}");
        assert!(output.stderr.is_empty(), "{name}: {output:?}");
    }
}

/// An explicit integer tensor narrowing runs end to end on the linked archive:
/// a flat `tensor<i16, [4]>` scaled by the scalar 2 gives the range-ruled
/// `tensor<i32, [4]>` product, the explicit `↦ tensor<i16, [4]>` retags it
/// without a store check, and the printed cells keep every logical value, as
/// the runner's shared-cell conversion does. (The floor-division quotient that
/// motivates the retag lowers through the collecting arithmetic entry, which
/// the JIT bridge serves; its lowering is proven in `lower_test.rs`.)
#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn host_tensor_object_prints_an_explicitly_retagged_integer_product() {
    let mut types = TypeTable::new();
    let narrow = types.sized_numeric(Primitive::Int, NumericWidth::I16);
    let wide = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let numerus = types.primitive(Primitive::Int);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(4));
    let narrow_tensor_id = types.intern(Type::Tensor(narrow, extent));
    let wide_tensor_id = types.intern(Type::Tensor(wide, extent));
    let narrow_tensor = MirType::semantic(narrow_tensor_id);
    let wide_tensor = MirType::semantic(wide_tensor_id);
    let data_list = MirType::semantic(types.array(narrow));
    let shape_list = MirType::semantic(types.array(numerus));
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let place = |id| MirPlace::local(MirLocalId(id));
    let construct = |id, ty, kind, items| {
        statement(MirStatementKind::Construct {
            destination: place(id),
            aggregate: MirAggregate {
                kind,
                ty,
                fields: MirAggregateFields::Ordered(items),
            },
        })
    };
    let call = |destination: Option<MirPlace>,
                intrinsic: MirIntrinsic,
                args: Vec<MirOperand>,
                return_ty: MirType| {
        statement(MirStatementKind::RuntimeCall {
            destination,
            call: MirRuntimeCall {
                intrinsic,
                args,
                return_ty,
            },
        })
    };
    let statements = vec![
        construct(0, narrow_tensor, MirAggregateKind::Tensor, vec![]),
        construct(
            1,
            data_list,
            MirAggregateKind::Array,
            vec![
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(1))),
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(2))),
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(3))),
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(4))),
            ],
        ),
        construct(
            2,
            shape_list,
            MirAggregateKind::Array,
            vec![MirAggregateItem::Operand(MirOperand::Constant(
                MirConstant::Int(4),
            ))],
        ),
        call(
            Some(place(0)),
            MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
            vec![
                MirOperand::Place(place(0)),
                MirOperand::Place(place(1)),
                MirOperand::Place(place(2)),
            ],
            narrow_tensor,
        ),
        call(
            Some(place(3)),
            MirIntrinsic::TensorLift(MirLiftOp::Mul),
            vec![
                MirOperand::Place(place(0)),
                MirOperand::Constant(MirConstant::Int(2)),
            ],
            wide_tensor,
        ),
        call(
            Some(place(4)),
            MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: wide_tensor,
                target_ty: narrow_tensor,
                params: Vec::new(),
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            }),
            vec![MirOperand::Place(place(3))],
            narrow_tensor,
        ),
        nota(MirOperand::Place(place(4)), unit),
    ];
    let locals = [
        narrow_tensor,
        data_list,
        shape_list,
        wide_tensor,
        narrow_tensor,
    ]
    .into_iter()
    .zip(0..)
    .map(|(ty, id)| MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: false,
        span: span(),
    })
    .collect();
    let program = MirProgram {
        functions: vec![function(
            1,
            vec![],
            locals,
            vec![],
            vec![block(0, statements, MirTerminatorKind::Return(None))],
            unit,
        )],
    };
    let output = build_and_run_emitter(
        "tensor-integer-retag",
        &program,
        &types,
        &mut Interner::new(),
        true,
    );
    assert!(output.status.success(), "retag program failed: {output:?}");
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        "[2, 4, 6, 8]\n",
        "the retagged product keeps every logical cell"
    );
    assert!(output.stderr.is_empty(), "retag program: {output:?}");
}

/// One `i8` tensor matmul program: create a `ti8[1, 3]` receiver and a
/// `ti8[3, 1]` argument by scalar fill, multiply them, and read the single
/// finished cell. The MIR mirrors what package lowering emits for a small
/// integer tensor product whose element width is narrower than its carrier.
fn i8_matmul_program(
    types: &mut TypeTable,
    left_fill: i64,
    right_fill: i64,
) -> (MirProgram, TypeTable) {
    let i8_element = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I8));
    let mut tensor = |extents: &[u64]| {
        let axes = extents
            .iter()
            .map(|&n| types.intern_index(radix_types::IndexExpr::Literal(n)))
            .collect::<Vec<_>>();
        let shape = types.intern_index(radix_types::IndexExpr::Tuple(axes));
        MirType::semantic(types.intern(Type::Tensor(i8_element, shape)))
    };
    let left = tensor(&[1, 3]);
    let right = tensor(&[3, 1]);
    let product = tensor(&[1, 1]);
    let shape_list = MirType::semantic(types.array(types.primitive(Primitive::Int)));
    let element = MirType::semantic(i8_element);
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let place = |id| MirPlace::local(MirLocalId(id));
    let construct = |id, ty, kind, items| {
        statement(MirStatementKind::Construct {
            destination: place(id),
            aggregate: MirAggregate {
                kind,
                ty,
                fields: MirAggregateFields::Ordered(items),
            },
        })
    };
    let shape_of = |extents: &[u64]| {
        construct(
            3,
            shape_list,
            MirAggregateKind::Array,
            extents
                .iter()
                .map(|&extent| {
                    MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                        i64::try_from(extent).unwrap(),
                    )))
                })
                .collect(),
        )
    };
    let call = |destination: Option<MirPlace>,
                op: MirCollectionOp,
                args: Vec<MirOperand>,
                return_ty: MirType| {
        statement(MirStatementKind::RuntimeCall {
            destination,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(op),
                args,
                return_ty,
            },
        })
    };
    let statements = vec![
        construct(0, left, MirAggregateKind::Tensor, vec![]),
        construct(1, right, MirAggregateKind::Tensor, vec![]),
        construct(2, product, MirAggregateKind::Tensor, vec![]),
        shape_of(&[1, 3]),
        assign(
            place(4),
            0,
            element,
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(left_fill))),
        ),
        call(
            Some(place(0)),
            MirCollectionOp::TensorCreate,
            vec![
                MirOperand::Place(place(0)),
                MirOperand::Place(place(4)),
                MirOperand::Place(place(3)),
            ],
            left,
        ),
        shape_of(&[3, 1]),
        assign(
            place(4),
            1,
            element,
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(right_fill))),
        ),
        call(
            Some(place(1)),
            MirCollectionOp::TensorCreate,
            vec![
                MirOperand::Place(place(1)),
                MirOperand::Place(place(4)),
                MirOperand::Place(place(3)),
            ],
            right,
        ),
        call(
            Some(place(2)),
            MirCollectionOp::TensorMatMul,
            vec![MirOperand::Place(place(0)), MirOperand::Place(place(1))],
            product,
        ),
        shape_of(&[0, 0]),
        call(
            Some(place(4)),
            MirCollectionOp::TensorGet,
            vec![MirOperand::Place(place(2)), MirOperand::Place(place(3))],
            element,
        ),
        nota(MirOperand::Place(place(4)), unit),
    ];
    let locals = [left, right, product, shape_list, element]
        .into_iter()
        .zip(0..)
        .map(|(ty, id)| MirLocal {
            id: MirLocalId(id),
            name: None,
            ty,
            mutable: false,
            span: span(),
        })
        .collect();
    let program = MirProgram {
        functions: vec![function(
            1,
            vec![],
            locals,
            vec![],
            vec![block(0, statements, MirTerminatorKind::Return(None))],
            unit,
        )],
    };
    (program, types.clone())
}

/// A finished `i8` matmul cell past the element width ends the run at its
/// store: the dot is exact, and only the landing cell is refused.
#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn host_tensor_i8_matmul_traps_when_a_finished_cell_leaves_i8() {
    let mut types = TypeTable::new();
    let (program, types) = i8_matmul_program(&mut types, 100, 1);
    let output = build_and_run_emitter(
        "tensor-i8-matmul-trap",
        &program,
        &types,
        &mut Interner::new(),
        true,
    );
    assert_eq!(output.status.code(), Some(70), "{output:?}");
    assert!(
        output.stdout.is_empty(),
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert_eq!(
        String::from_utf8_lossy(&output.stderr),
        "error: 300 does not fit in `i8` (tensor element)\n",
    );
}

/// An in-range `i8` matmul cell is stored exactly: three exact partial dots of
/// ten land as one finished `30`.
#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn host_tensor_i8_matmul_stores_in_range_cells_exactly() {
    let mut types = TypeTable::new();
    let (program, types) = i8_matmul_program(&mut types, 10, 1);
    let output = build_and_run_emitter(
        "tensor-i8-matmul-exact",
        &program,
        &types,
        &mut Interner::new(),
        true,
    );
    assert!(output.status.success(), "{output:?}");
    assert_eq!(String::from_utf8_lossy(&output.stdout), "30\n");
    assert!(
        output.stderr.is_empty(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// JSON struct extraction must apply the target field's scalar invariants, not just its box tag.
/// Invalid ASCII and character payloads take the conversion recovery; valid non-ASCII
/// single-scalar characters remain accepted.
#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn json_struct_decode_validates_ascii_and_character_fields() {
    let (mut program, mut types) = fixture(vec![], vec![]);
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let json = MirType::semantic(types.primitive(Primitive::Json));
    let ascii = MirType::semantic(types.primitive(Primitive::Ascii));
    let one = types.intern_index(radix_types::IndexExpr::Literal(1));
    let character = MirType::semantic(types.intern(Type::BoundedString { capacity: one }));
    let definition = DefId(73);
    let record = MirType::semantic(types.intern(Type::Struct(definition)));
    let mut interner = Interner::new();
    let ascii_field = interner.intern("ascii");
    let character_field = interner.intern("character");
    let fallback_ascii = interner.intern("fallback");
    let fallback_character = interner.intern("!");

    let cases = [("Plain", "é"), ("é", "x"), ("A", ""), ("A", "ab")];
    let mut locals = vec![local(0, record)];
    let mut statements = vec![statement(MirStatementKind::Construct {
        destination: MirPlace::local(MirLocalId(0)),
        aggregate: MirAggregate {
            kind: MirAggregateKind::Struct(definition),
            ty: record,
            fields: MirAggregateFields::Named(vec![
                MirNamedOperand {
                    name: ascii_field,
                    value: MirOperand::Constant(MirConstant::Ascii(fallback_ascii)),
                },
                MirNamedOperand {
                    name: character_field,
                    value: MirOperand::Constant(MirConstant::String(fallback_character)),
                },
            ]),
        },
    })];

    for (index, (ascii_value, character_value)) in cases.into_iter().enumerate() {
        let input_id = u32::try_from(index * 2 + 1).expect("local id");
        let output_id = input_id + 1;
        let input = MirLocalId(input_id);
        let output = MirLocalId(output_id);
        locals.push(local(input_id, json));
        locals.push(local(output_id, record));

        let ascii_key = interner.intern("ascii");
        let character_key = interner.intern("character");
        let ascii_value = interner.intern(ascii_value);
        let character_value = interner.intern(character_value);
        statements.push(statement(MirStatementKind::Construct {
            destination: MirPlace::local(input),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Map,
                ty: json,
                fields: MirAggregateFields::Keyed(vec![
                    MirKeyValueOperand {
                        key: MirOperand::Constant(MirConstant::String(ascii_key)),
                        value: MirOperand::Constant(MirConstant::String(ascii_value)),
                    },
                    MirKeyValueOperand {
                        key: MirOperand::Constant(MirConstant::String(character_key)),
                        value: MirOperand::Constant(MirConstant::String(character_value)),
                    },
                ]),
            },
        }));
        statements.push(statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(output)),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: json,
                    target_ty: record,
                    params: Vec::new(),
                    recovery: Some(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![MirOperand::Place(MirPlace::local(input))],
                return_ty: record,
            },
        }));
        for field in [ascii_field, character_field] {
            statements.push(nota(
                MirOperand::Place(MirPlace {
                    base: MirPlaceBase::Local(output),
                    projections: vec![MirProjection::Field(field)],
                }),
                vacuum,
            ));
        }
    }
    program.functions[1].locals = locals;
    program.functions[1].blocks[0].statements.extend(statements);

    let mut structs = radix_mir_clif::StructMeta::default();
    structs
        .order
        .insert(definition, vec![ascii_field, character_field]);
    structs.fields.insert(
        definition,
        [(ascii_field, ascii), (character_field, character)]
            .into_iter()
            .collect(),
    );
    structs.names.insert(definition, "ScalarFields".to_owned());

    let output = build_and_run_with_structs(
        "json-scalar-fields",
        &program,
        &types,
        &mut interner,
        false,
        &structs,
    );
    assert!(
        output.status.success(),
        "native execution failed: {}",
        String::from_utf8_lossy(&output.stderr),
    );
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        "3628800\n1.5\ntrue\nPlain\né\nfallback\n!\nfallback\n!\nfallback\n!\n",
    );
}

/// A genus conversion reads its source through a map. A `value` root holding a scalar or null,
/// and a nested genus field whose payload is another kind, take the conversion recovery; neither
/// payload is dereferenced as a map handle.
#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn json_struct_decode_recovers_from_non_map_payloads() {
    let (mut program, mut types) = fixture(vec![], vec![]);
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let json = MirType::semantic(types.primitive(Primitive::Json));
    let value = MirType::semantic(types.primitive(Primitive::Value));
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let child_def = DefId(74);
    let parent_def = DefId(75);
    let child = MirType::semantic(types.intern(Type::Struct(child_def)));
    let parent = MirType::semantic(types.intern(Type::Struct(parent_def)));
    let mut interner = Interner::new();
    let amount = interner.intern("value");
    let nested = interner.intern("child");
    let place = |id| MirPlace::local(MirLocalId(id));

    let mut locals = vec![local(0, child), local(1, parent)];
    let mut statements = vec![
        statement(MirStatementKind::Construct {
            destination: place(0),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Struct(child_def),
                ty: child,
                fields: MirAggregateFields::Named(vec![MirNamedOperand {
                    name: amount,
                    value: MirOperand::Constant(MirConstant::Int(7)),
                }]),
            },
        }),
        statement(MirStatementKind::Construct {
            destination: place(1),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Struct(parent_def),
                ty: parent,
                fields: MirAggregateFields::Named(vec![MirNamedOperand {
                    name: nested,
                    value: MirOperand::Place(place(0)),
                }]),
            },
        }),
    ];

    // Two parsed documents whose nested genus field carries a payload of another kind, then
    // `value` roots that hold a scalar and null instead of an object.
    let sources = [
        MirOperand::Constant(MirConstant::Bool(true)),
        MirOperand::Constant(MirConstant::Int(5)),
    ];
    for (index, payload) in sources.into_iter().enumerate() {
        let document_id = u32::try_from(index * 2 + 2).expect("local id");
        let decoded_id = document_id + 1;
        locals.push(local(document_id, json));
        locals.push(local(decoded_id, parent));
        statements.push(statement(MirStatementKind::Construct {
            destination: place(document_id),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Map,
                ty: json,
                fields: MirAggregateFields::Keyed(vec![MirKeyValueOperand {
                    key: MirOperand::Constant(MirConstant::String(nested)),
                    value: payload,
                }]),
            },
        }));
        statements.push(statement(MirStatementKind::RuntimeCall {
            destination: Some(place(decoded_id)),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: json,
                    target_ty: parent,
                    params: Vec::new(),
                    recovery: Some(MirOperand::Place(place(1))),
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![MirOperand::Place(place(document_id))],
                return_ty: parent,
            },
        }));
        statements.push(nota(
            MirOperand::Place(MirPlace {
                base: MirPlaceBase::Local(MirLocalId(decoded_id)),
                projections: vec![MirProjection::Field(nested), MirProjection::Field(amount)],
            }),
            vacuum,
        ));
    }

    locals.push(local(6, value));
    locals.push(local(7, parent));
    statements.push(statement(MirStatementKind::RuntimeCall {
        destination: Some(place(6)),
        call: MirRuntimeCall {
            intrinsic: MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: number,
                target_ty: value,
                params: Vec::new(),
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            }),
            args: vec![MirOperand::Constant(MirConstant::Int(42))],
            return_ty: value,
        },
    }));
    statements.push(statement(MirStatementKind::RuntimeCall {
        destination: Some(place(7)),
        call: MirRuntimeCall {
            intrinsic: MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: value,
                target_ty: parent,
                params: Vec::new(),
                recovery: Some(MirOperand::Place(place(1))),
                recovery_block: None,
                struct_defaults: Vec::new(),
            }),
            args: vec![MirOperand::Place(place(6))],
            return_ty: parent,
        },
    }));
    statements.push(nota(
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(7)),
            projections: vec![MirProjection::Field(nested), MirProjection::Field(amount)],
        }),
        vacuum,
    ));

    // A null root has no payload and therefore no map handle to read either.
    locals.push(local(8, parent));
    statements.push(statement(MirStatementKind::RuntimeCall {
        destination: Some(place(8)),
        call: MirRuntimeCall {
            intrinsic: MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: value,
                target_ty: parent,
                params: Vec::new(),
                recovery: Some(MirOperand::Place(place(1))),
                recovery_block: None,
                struct_defaults: Vec::new(),
            }),
            args: vec![MirOperand::Constant(MirConstant::Nil)],
            return_ty: parent,
        },
    }));
    statements.push(nota(
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(8)),
            projections: vec![MirProjection::Field(nested), MirProjection::Field(amount)],
        }),
        vacuum,
    ));

    program.functions[1].locals = locals;
    program.functions[1].blocks[0].statements.extend(statements);

    let mut structs = radix_mir_clif::StructMeta::default();
    structs.order.insert(child_def, vec![amount]);
    structs
        .fields
        .insert(child_def, [(amount, number)].into_iter().collect());
    structs.names.insert(child_def, "Child".to_owned());
    structs.order.insert(parent_def, vec![nested]);
    structs
        .fields
        .insert(parent_def, [(nested, child)].into_iter().collect());
    structs.names.insert(parent_def, "Parent".to_owned());

    let output = build_and_run_with_structs(
        "json-non-map-payloads",
        &program,
        &types,
        &mut interner,
        false,
        &structs,
    );
    assert!(
        output.status.success(),
        "native execution failed: {}",
        String::from_utf8_lossy(&output.stderr),
    );
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        "3628800\n1.5\ntrue\n7\n7\n7\n7\n",
    );
}

/// Register lanes already have the list ABI carrier; exercise their bulk conversion with
/// the archive's tensor implementation as well as the corpus's in-process device bridge.
fn vector_to_tensor_program(
    types: &mut TypeTable,
    element: radix_types::TypeId,
    values: Vec<MirConstant>,
    dims: &[u64],
    recover: bool,
) -> MirProgram {
    let width = types.intern_index(radix_types::IndexExpr::Literal(values.len() as u64));
    let axes = dims
        .iter()
        .map(|&dim| types.intern_index(radix_types::IndexExpr::Literal(dim)))
        .collect();
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(axes));
    let vector = MirType::semantic(types.intern(Type::Vector(element, width)));
    let tensor = MirType::semantic(types.intern(Type::Tensor(element, shape)));
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let place = |id| MirPlace::local(MirLocalId(id));
    let statements = vec![
        statement(MirStatementKind::Construct {
            destination: place(0),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Vector,
                ty: vector,
                fields: MirAggregateFields::Ordered(
                    values
                        .into_iter()
                        .map(|value| MirAggregateItem::Operand(MirOperand::Constant(value)))
                        .collect(),
                ),
            },
        }),
        statement(MirStatementKind::Construct {
            destination: place(2),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Tensor,
                ty: tensor,
                fields: MirAggregateFields::Ordered(Vec::new()),
            },
        }),
        statement(MirStatementKind::RuntimeCall {
            destination: Some(place(1)),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: vector,
                    target_ty: tensor,
                    params: Vec::new(),
                    recovery: recover.then(|| MirOperand::Place(place(2))),
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![MirOperand::Place(place(0))],
                return_ty: tensor,
            },
        }),
        nota(MirOperand::Place(place(1)), unit),
    ];
    let locals = [vector, tensor, tensor]
        .into_iter()
        .zip(0..)
        .map(|(ty, id)| MirLocal {
            id: MirLocalId(id),
            name: None,
            ty,
            mutable: false,
            span: span(),
        })
        .collect();
    MirProgram {
        functions: vec![function(
            1,
            vec![],
            locals,
            vec![],
            vec![block(0, statements, MirTerminatorKind::Return(None))],
            unit,
        )],
    }
}

#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn vector_to_tensor_copies_lanes_in_order_and_preserves_scalar_kinds() {
    for (element, values, expected) in [
        (
            Type::SizedNumeric(Primitive::Float, NumericWidth::F32),
            vec![MirConstant::Float(1.25), MirConstant::Float(-2.5)],
            "[1.25, -2.5]\n",
        ),
        (
            Type::SizedNumeric(Primitive::Int, NumericWidth::I32),
            vec![MirConstant::Int(-7), MirConstant::Int(42)],
            "[-7, 42]\n",
        ),
        (
            Type::Primitive(Primitive::Bool),
            vec![MirConstant::Bool(true), MirConstant::Bool(false)],
            "[true, false]\n",
        ),
    ] {
        let mut types = TypeTable::new();
        let element = types.intern(element);
        let program = vector_to_tensor_program(&mut types, element, values, &[1, 2], false);
        let (program, types, interner) =
            console_fixture_test::finish(&program, &types, &Interner::new(), true);
        let route = radix_mir_clif::capability::DeviceRoute::default();
        let verdict =
            radix_mir_clif::capability::classify_with_types_and_device(&program, &types, &route);
        assert!(verdict.is_capable(), "{verdict:?}");
        assert!(!radix_mir_clif::capability::classify_with_types(&program, &types).is_capable());
        let output = build_and_run_emitter(
            "vector-to-tensor",
            &program,
            &types,
            &mut interner.clone(),
            true,
        );
        assert!(output.status.success(), "{output:?}");
        assert_eq!(String::from_utf8_lossy(&output.stdout), expected);
    }
}

#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn vector_to_tensor_count_mismatch_recovers_or_reports_the_vector_failure() {
    for recover in [true, false] {
        let mut types = TypeTable::new();
        let element = types.primitive(Primitive::Int);
        let program = vector_to_tensor_program(
            &mut types,
            element,
            vec![MirConstant::Int(7)],
            &[2],
            recover,
        );
        let output = build_and_run_emitter(
            "vector-tensor-mismatch",
            &program,
            &types,
            &mut Interner::new(),
            true,
        );
        if recover {
            assert!(output.status.success(), "{output:?}");
            // An empty tensor construction is the runtime's rank-zero zero cell, not a
            // zero-length axis. Seeing it proves the failed construction selected recovery.
            assert_eq!(String::from_utf8_lossy(&output.stdout), "[0]\n");
        } else {
            assert!(!output.status.success(), "{output:?}");
            assert!(
                String::from_utf8_lossy(&output.stderr)
                    .contains("vector to tensor conversion failed"),
                "{output:?}"
            );
        }
    }
}

#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn rectangular_matrix_cells_display_and_value_copies_link_and_run() {
    let (mut program, mut types) = fixture(vec![], vec![]);
    let element = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let rows = types.intern_index(radix_types::IndexExpr::Literal(2));
    let columns = types.intern_index(radix_types::IndexExpr::Literal(3));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![rows, columns]));
    let matrix = MirType::semantic(types.intern(Type::Matrix(element.semantic_id(), shape)));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let cell = |id| MirPlace {
        base: MirPlaceBase::Temp(MirTempId(id)),
        projections: vec![MirProjection::MatrixCell { row: 1, column: 2 }],
    };
    program.functions[1]
        .temps
        .extend([temp(1, matrix), temp(2, matrix), temp(3, element)]);
    program.functions[1].blocks[0].statements.extend([
        statement(MirStatementKind::Construct {
            destination: MirPlace::temp(MirTempId(1)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Matrix,
                ty: matrix,
                fields: MirAggregateFields::Ordered(
                    (1..=6)
                        .map(|n| {
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Float(
                                f64::from(n),
                            )))
                        })
                        .collect(),
                ),
            },
        }),
        assign(
            MirPlace::temp(MirTempId(2)),
            10,
            matrix,
            MirValueKind::Operand(MirOperand::Temp(MirTempId(1))),
        ),
        assign(
            cell(2),
            11,
            element,
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(9.25))),
        ),
        assign(
            MirPlace::temp(MirTempId(3)),
            12,
            element,
            MirValueKind::Operand(MirOperand::Place(cell(2))),
        ),
        nota(MirOperand::Temp(MirTempId(3)), vacuum),
        nota(MirOperand::Temp(MirTempId(1)), vacuum),
        nota(MirOperand::Temp(MirTempId(2)), vacuum),
    ]);
    let run = build_and_run("rectangular-matrix", &program, &types, &mut Interner::new());
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        concat!(
            "3628800\n1.5\ntrue\n9.25\n",
            "[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]\n",
            "[[1.0, 2.0, 3.0], [4.0, 5.0, 9.25]]\n",
        )
    );
}

#[test]
fn rectangular_matrix_empty_axes_display_link_and_run() {
    let (mut program, mut types) = fixture(vec![], vec![]);
    let element = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    for (id, row_count, column_count) in [(1, 2, 0), (2, 0, 2)] {
        let rows = types.intern_index(radix_types::IndexExpr::Literal(row_count));
        let columns = types.intern_index(radix_types::IndexExpr::Literal(column_count));
        let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![rows, columns]));
        let matrix = MirType::semantic(types.intern(Type::Matrix(element.semantic_id(), shape)));
        program.functions[1].temps.push(temp(id, matrix));
        program.functions[1].blocks[0].statements.extend([
            statement(MirStatementKind::Construct {
                destination: MirPlace::temp(MirTempId(id)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Matrix,
                    ty: matrix,
                    fields: MirAggregateFields::Ordered(Vec::new()),
                },
            }),
            nota(MirOperand::Temp(MirTempId(id)), vacuum),
        ]);
    }
    let run = build_and_run("empty-matrix-axes", &program, &types, &mut Interner::new());
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "3628800\n1.5\ntrue\n[[], []]\n[]\n"
    );
}

/// The exact-intermediate store programs for `i64::MIN / -1` (rulings 14 / 17):
/// two unsized `numerus` locals divide to the exact `2^63`, and a checked
/// declaration store lands it in a sized slot of `width`. The store conversion
/// carries the named slot, as the compiler's implicit store node does.
fn min_over_minus_one_store_program(
    types: &mut TypeTable,
    interner: &mut Interner,
    width: NumericWidth,
    slot: &str,
) -> (MirProgram, TypeTable) {
    let numerus = MirType::semantic(types.primitive(Primitive::Int));
    let sized = MirType::semantic(types.sized_numeric(Primitive::Int, width));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let mut minuend = local(0, numerus);
    minuend.mutable = true;
    let mut divisor = local(1, numerus);
    divisor.mutable = true;
    let statements = vec![
        assign(
            MirPlace::local(MirLocalId(0)),
            30,
            numerus,
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(i64::MIN))),
        ),
        assign(
            MirPlace::local(MirLocalId(1)),
            31,
            numerus,
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(-1))),
        ),
        assign(
            MirPlace::temp(MirTempId(0)),
            32,
            numerus,
            binary(
                MirBinOp::Div,
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Place(MirPlace::local(MirLocalId(1))),
            ),
        ),
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(2))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: Some(radix_hir::HirStoreSite {
                        kind: radix_hir::HirStoreKind::Declaration,
                        slot: Some(interner.intern(slot)),
                        inferred_from: None,
                        inferred_text: None,
                    }),
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: numerus,
                    target_ty: sized,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![MirOperand::Temp(MirTempId(0))],
                return_ty: sized,
            },
        }),
        nota(MirOperand::Place(MirPlace::local(MirLocalId(2))), vacuum),
    ];
    let incipit = function(
        1,
        vec![],
        vec![minuend, divisor, local(2, sized)],
        vec![temp(0, numerus)],
        vec![block(0, statements, MirTerminatorKind::Return(None))],
        vacuum,
    );
    let table = take_table(types);
    (
        MirProgram {
            functions: vec![incipit],
        },
        table,
    )
}

/// `i64::MIN / -1` is the exact `2^63`: the checked store into `u64` lands the
/// whole value and prints it, while the same store into `i64` traps at the
/// slot, naming the value and the declaration. Only the store decides.
#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn min_over_minus_one_stores_exact_in_u64_and_traps_only_in_i64() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let (program, table) =
        min_over_minus_one_store_program(&mut types, &mut interner, NumericWidth::U64, "q");
    let run = build_and_run("min-over-minus-one-u64", &program, &table, &mut interner);
    assert!(
        run.status.success(),
        "exit {:?}: {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "9223372036854775808\n"
    );

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let (program, table) =
        min_over_minus_one_store_program(&mut types, &mut interner, NumericWidth::I64, "r");
    let run = build_and_run("min-over-minus-one-i64", &program, &table, &mut interner);
    assert_eq!(run.status.code(), Some(70));
    assert_eq!(String::from_utf8_lossy(&run.stdout), "");
    assert!(
        String::from_utf8_lossy(&run.stderr)
            .contains("9223372036854775808 does not fit in `i64` (declaration of `r`)"),
        "stderr: {}",
        String::from_utf8_lossy(&run.stderr)
    );
}

/// A stepped walk over `def#7`, a producer printing `i + 100` before each `cede i`: unbounded
/// when `limit` is `None`, else `while i < limit`. The entry (function 1) prints each value,
/// leaves the walk after `stop`, then prints 999. With `filtered` the entry walks `def#8`
/// instead, a producer whose body walks `def#7` and cedes only its even values.
fn stepped_walk_program(limit: Option<i64>, stop: i64, filtered: bool) -> (MirProgram, TypeTable) {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let number = MirType::semantic(numerus);
    let bivalens = MirType::semantic(types.primitive(Primitive::Bool));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let list = MirType::semantic(types.intern(Type::Array(numerus)));
    let int = |value| MirOperand::Constant(MirConstant::Int(value));
    let at = |id| MirOperand::Place(MirPlace::local(MirLocalId(id)));
    let runtime = |intrinsic, args, destination, return_ty| {
        statement(MirStatementKind::RuntimeCall {
            destination,
            call: MirRuntimeCall {
                intrinsic,
                args,
                return_ty,
            },
        })
    };

    // Producer locals: 0 = i. Temps: 0 = i + 100, 1 = cede result, 2 = i < limit.
    let produce = vec![
        assign(
            MirPlace::temp(MirTempId(0)),
            1,
            number,
            binary(MirBinOp::Add, at(0), int(100)),
        ),
        nota(MirOperand::Temp(MirTempId(0)), vacuum),
        runtime(
            MirIntrinsic::Suspend,
            vec![at(0)],
            Some(MirPlace::temp(MirTempId(1))),
            number,
        ),
        assign(
            MirPlace::local(MirLocalId(0)),
            2,
            number,
            binary(MirBinOp::Add, at(0), int(1)),
        ),
    ];
    let start = block(
        0,
        vec![assign(
            MirPlace::local(MirLocalId(0)),
            0,
            number,
            MirValueKind::Operand(int(0)),
        )],
        MirTerminatorKind::Goto(MirBlockId(1)),
    );
    let producer_blocks = match limit {
        None => vec![
            start,
            block(1, produce, MirTerminatorKind::Goto(MirBlockId(1))),
        ],
        Some(limit) => vec![
            start,
            block(
                1,
                vec![assign(
                    MirPlace::temp(MirTempId(2)),
                    3,
                    bivalens,
                    binary(MirBinOp::Lt, at(0), int(limit)),
                )],
                MirTerminatorKind::Branch {
                    condition: MirOperand::Temp(MirTempId(2)),
                    then_block: MirBlockId(2),
                    else_block: MirBlockId(3),
                },
            ),
            block(2, produce, MirTerminatorKind::Goto(MirBlockId(1))),
            block(3, vec![], MirTerminatorKind::Return(None)),
        ],
    };
    let mut producer = function(
        0,
        vec![],
        vec![MirLocal {
            mutable: true,
            ..local(0, number)
        }],
        vec![temp(0, number), temp(1, number), temp(2, bivalens)],
        producer_blocks,
        vacuum,
    );
    producer.source = Some(DefId(7));
    producer.is_generator = true;

    // Entry locals: 0 = index, 1 = x. Temps: 0 = cursor, 1 = length, 2 = index < length,
    // 3 = x == stop, 4 = index + 1.
    let cursor = MirPlace::temp(MirTempId(0));
    let element = MirPlace {
        base: MirPlaceBase::Temp(MirTempId(0)),
        projections: vec![MirProjection::Index(at(0))],
    };
    let entry = function(
        1,
        vec![],
        vec![
            MirLocal {
                mutable: true,
                ..local(0, number)
            },
            MirLocal {
                mutable: true,
                ..local(1, number)
            },
        ],
        vec![
            temp(0, list),
            temp(1, number),
            temp(2, bivalens),
            temp(3, bivalens),
            temp(4, number),
        ],
        vec![
            block(
                0,
                vec![
                    runtime(
                        MirIntrinsic::CursorStream(MirCursorStream {
                            callee: if filtered { DefId(8) } else { DefId(7) },
                            stepped: true,
                        }),
                        vec![],
                        Some(cursor.clone()),
                        list,
                    ),
                    assign(
                        MirPlace::local(MirLocalId(0)),
                        0,
                        number,
                        MirValueKind::Operand(int(0)),
                    ),
                ],
                MirTerminatorKind::Goto(MirBlockId(1)),
            ),
            block(
                1,
                vec![
                    runtime(
                        MirIntrinsic::Collection(MirCollectionOp::Length),
                        vec![MirOperand::Place(cursor)],
                        Some(MirPlace::temp(MirTempId(1))),
                        number,
                    ),
                    assign(
                        MirPlace::temp(MirTempId(2)),
                        1,
                        bivalens,
                        binary(MirBinOp::Lt, at(0), MirOperand::Temp(MirTempId(1))),
                    ),
                ],
                MirTerminatorKind::Branch {
                    condition: MirOperand::Temp(MirTempId(2)),
                    then_block: MirBlockId(2),
                    else_block: MirBlockId(4),
                },
            ),
            block(
                2,
                vec![
                    assign(
                        MirPlace::local(MirLocalId(1)),
                        2,
                        number,
                        MirValueKind::Operand(MirOperand::Place(element)),
                    ),
                    nota(at(1), vacuum),
                    assign(
                        MirPlace::temp(MirTempId(3)),
                        3,
                        bivalens,
                        binary(MirBinOp::Eq, at(1), int(stop)),
                    ),
                ],
                MirTerminatorKind::Branch {
                    condition: MirOperand::Temp(MirTempId(3)),
                    then_block: MirBlockId(4),
                    else_block: MirBlockId(3),
                },
            ),
            block(
                3,
                vec![
                    assign(
                        MirPlace::temp(MirTempId(4)),
                        4,
                        number,
                        binary(MirBinOp::Add, at(0), int(1)),
                    ),
                    assign(
                        MirPlace::local(MirLocalId(0)),
                        5,
                        number,
                        MirValueKind::Operand(MirOperand::Temp(MirTempId(4))),
                    ),
                ],
                MirTerminatorKind::Goto(MirBlockId(1)),
            ),
            block(
                4,
                vec![nota(int(999), vacuum)],
                MirTerminatorKind::Return(None),
            ),
        ],
        vacuum,
    );
    let mut functions = vec![producer, entry];
    if filtered {
        functions.push(evens_over(&mut types, DefId(7), DefId(8)));
    }
    (MirProgram { functions }, types)
}

/// Function 2, source `filter`: walks the producer `source` and cedes only its even values.
fn evens_over(types: &mut TypeTable, source: DefId, filter: DefId) -> MirFunction {
    let numerus = types.primitive(Primitive::Int);
    let number = MirType::semantic(numerus);
    let bivalens = MirType::semantic(types.primitive(Primitive::Bool));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let list = MirType::semantic(types.intern(Type::Array(numerus)));
    let int = |value| MirOperand::Constant(MirConstant::Int(value));
    let at = |id| MirOperand::Place(MirPlace::local(MirLocalId(id)));
    let runtime = |intrinsic, args, destination, return_ty| {
        statement(MirStatementKind::RuntimeCall {
            destination,
            call: MirRuntimeCall {
                intrinsic,
                args,
                return_ty,
            },
        })
    };
    // Locals: 0 = index, 1 = n. Temps: 0 = cursor, 1 = length, 2 = index < length,
    // 3 = n % 2, 4 = even?, 5 = cede result, 6 = index + 1.
    let cursor = MirPlace::temp(MirTempId(0));
    let element = MirPlace {
        base: MirPlaceBase::Temp(MirTempId(0)),
        projections: vec![MirProjection::Index(at(0))],
    };
    let mut filter_fn = function(
        2,
        vec![],
        vec![
            MirLocal {
                mutable: true,
                ..local(0, number)
            },
            MirLocal {
                mutable: true,
                ..local(1, number)
            },
        ],
        vec![
            temp(0, list),
            temp(1, number),
            temp(2, bivalens),
            temp(3, number),
            temp(4, bivalens),
            temp(5, number),
            temp(6, number),
        ],
        vec![
            block(
                0,
                vec![
                    runtime(
                        MirIntrinsic::CursorStream(MirCursorStream {
                            callee: source,
                            stepped: true,
                        }),
                        vec![],
                        Some(cursor.clone()),
                        list,
                    ),
                    assign(
                        MirPlace::local(MirLocalId(0)),
                        0,
                        number,
                        MirValueKind::Operand(int(0)),
                    ),
                ],
                MirTerminatorKind::Goto(MirBlockId(1)),
            ),
            block(
                1,
                vec![
                    runtime(
                        MirIntrinsic::Collection(MirCollectionOp::Length),
                        vec![MirOperand::Place(cursor)],
                        Some(MirPlace::temp(MirTempId(1))),
                        number,
                    ),
                    assign(
                        MirPlace::temp(MirTempId(2)),
                        1,
                        bivalens,
                        binary(MirBinOp::Lt, at(0), MirOperand::Temp(MirTempId(1))),
                    ),
                ],
                MirTerminatorKind::Branch {
                    condition: MirOperand::Temp(MirTempId(2)),
                    then_block: MirBlockId(2),
                    else_block: MirBlockId(5),
                },
            ),
            block(
                2,
                vec![
                    assign(
                        MirPlace::local(MirLocalId(1)),
                        2,
                        number,
                        MirValueKind::Operand(MirOperand::Place(element)),
                    ),
                    assign(
                        MirPlace::temp(MirTempId(3)),
                        3,
                        number,
                        binary(MirBinOp::Mod, at(1), int(2)),
                    ),
                    assign(
                        MirPlace::temp(MirTempId(4)),
                        4,
                        bivalens,
                        binary(MirBinOp::Eq, MirOperand::Temp(MirTempId(3)), int(0)),
                    ),
                ],
                MirTerminatorKind::Branch {
                    condition: MirOperand::Temp(MirTempId(4)),
                    then_block: MirBlockId(3),
                    else_block: MirBlockId(4),
                },
            ),
            block(
                3,
                vec![runtime(
                    MirIntrinsic::Suspend,
                    vec![at(1)],
                    Some(MirPlace::temp(MirTempId(5))),
                    number,
                )],
                MirTerminatorKind::Goto(MirBlockId(4)),
            ),
            block(
                4,
                vec![
                    assign(
                        MirPlace::temp(MirTempId(6)),
                        5,
                        number,
                        binary(MirBinOp::Add, at(0), int(1)),
                    ),
                    assign(
                        MirPlace::local(MirLocalId(0)),
                        6,
                        number,
                        MirValueKind::Operand(MirOperand::Temp(MirTempId(6))),
                    ),
                ],
                MirTerminatorKind::Goto(MirBlockId(1)),
            ),
            block(5, vec![], MirTerminatorKind::Return(None)),
        ],
        vacuum,
    );
    filter_fn.source = Some(filter);
    filter_fn.is_generator = true;
    filter_fn
}

/// A stepped walk over an effectful producer runs it lazily on the runtime's resumable producer:
/// producer and consumer lines interleave, an early break abandons an endless producer, and a
/// bounded producer runs to its end.
#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn stepped_walk_interleaves_with_a_resumable_producer() {
    let mut interner = Interner::new();
    let (program, types) = stepped_walk_program(None, 3, false);
    let output = build_and_run("stepped-endless", &program, &types, &mut interner);
    assert!(output.status.success(), "{output:?}");
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        "100\n0\n101\n1\n102\n2\n103\n3\n999\n",
        "each produce line precedes its consume line, and the break ends the endless producer"
    );

    let (program, types) = stepped_walk_program(Some(3), -1, false);
    let output = build_and_run("stepped-bounded", &program, &types, &mut interner);
    assert!(output.status.success(), "{output:?}");
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        "100\n0\n101\n1\n102\n2\n999\n"
    );

    // A producer whose body walks the endless producer: each value reaches the entry only
    // through the filter, which is never confused with the producer it started.
    let (program, types) = stepped_walk_program(None, 4, true);
    let output = build_and_run("stepped-filtered", &program, &types, &mut interner);
    assert!(output.status.success(), "{output:?}");
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        "100\n0\n101\n102\n2\n103\n104\n4\n999\n"
    );
}

/// One fill row: a rank-one tf64 tensor whose cells repeat across one row of the
/// receiver's last axis.
struct FillRowCase {
    name: &'static str,
    rows: usize,
    columns: usize,
    fill: [f64; 2],
}

/// Independent shape-aware reference for the AIR `Fill` row broadcast: a rank-one
/// fill of extent `rows` tiles each cell across one row of `columns` columns, the
/// exact expansion of a last-axis reduction. Used instead of replaying the
/// lowering so a wrong broadcast cannot agree with itself.
fn fill_row_broadcast(rows: usize, columns: usize, fill: &[f64]) -> Vec<f64> {
    assert_eq!(
        fill.len(),
        rows,
        "AIR Fill row rule: fill extent equals receiver rows"
    );
    (0..rows * columns)
        .map(|index| fill[index / columns])
        .collect()
}

/// Format one dense row-major line the way `nota` prints dense tensor cells.
fn dense_line(cells: &[f64]) -> String {
    let rendered: Vec<String> = cells.iter().map(|cell| format!("{cell}")).collect();
    format!("[{}]\n", rendered.join(", "))
}

/// Format a zero-filled dense tensor the way the tensor printer renders floats.
fn zero_dense_line(count: usize) -> String {
    format!("[{}]\n", vec!["0.0"; count].join(", "))
}

/// One program body shared by the row-broadcast and scalar-fill execution tests:
/// build the receiver with `TensorCreate`, optionally build a rank-one fill
/// tensor with `TensorFromFlat`, run one bound and one dropped `TensorFill`, and
/// print the bound result, untouched receiver, and mutated receiver.
struct FillProgram {
    receiver_shape: Vec<i64>,
    fill_data: Vec<MirConstant>,
    fill_shape: Vec<i64>,
    fill_scalar: MirConstant,
}

fn fill_row_program(case: &FillProgram, types: &mut TypeTable) -> (MirProgram, TypeTable) {
    let float_id = types.primitive(Primitive::Float);
    let integer_id = types.primitive(Primitive::Int);
    let receiver_axes: Vec<_> = case
        .receiver_shape
        .iter()
        .map(|extent| radix_types::IndexExpr::Literal(*extent as u64))
        .map(|expr| types.intern_index(expr))
        .collect();
    let tensor_element = types.intern_index(radix_types::IndexExpr::Tuple(receiver_axes));
    let receiver_id = types.intern(Type::Tensor(float_id, tensor_element));
    let receiver = MirType::semantic(receiver_id);
    let fill_axes: Vec<_> = case
        .fill_shape
        .iter()
        .map(|extent| radix_types::IndexExpr::Literal(*extent as u64))
        .map(|expr| types.intern_index(expr))
        .collect();
    let fill_extents = types.intern_index(radix_types::IndexExpr::Tuple(fill_axes));
    let fill_tensor = MirType::semantic(types.intern(Type::Tensor(float_id, fill_extents)));
    let shape_list = MirType::semantic(types.array(integer_id));
    let data_list = MirType::semantic(types.array(float_id));
    let float = MirType::semantic(float_id);
    let unit = MirType::semantic(types.primitive(Primitive::Void));

    let place = |id| MirPlace::local(MirLocalId(id));
    let construct = |id, ty, kind, items| {
        statement(MirStatementKind::Construct {
            destination: place(id),
            aggregate: MirAggregate {
                kind,
                ty,
                fields: MirAggregateFields::Ordered(items),
            },
        })
    };
    let call = |destination: Option<MirPlace>,
                intrinsic: MirIntrinsic,
                args: Vec<MirOperand>,
                return_ty: MirType| {
        statement(MirStatementKind::RuntimeCall {
            destination,
            call: MirRuntimeCall {
                intrinsic,
                args,
                return_ty,
            },
        })
    };
    let list_items = |items: &[MirConstant]| {
        items
            .iter()
            .map(|item| MirAggregateItem::Operand(MirOperand::Constant(item.clone())))
            .collect()
    };
    let mut statements = vec![
        construct(0, receiver, MirAggregateKind::Tensor, vec![]),
        construct(
            1,
            shape_list,
            MirAggregateKind::Array,
            list_items(
                &case
                    .receiver_shape
                    .iter()
                    .map(|extent| MirConstant::Int(*extent))
                    .collect::<Vec<_>>(),
            ),
        ),
        assign(
            place(2),
            0,
            float,
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(0.0))),
        ),
        call(
            Some(place(0)),
            MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
            vec![
                MirOperand::Place(place(0)),
                MirOperand::Place(place(2)),
                MirOperand::Place(place(1)),
            ],
            receiver,
        ),
        construct(3, fill_tensor, MirAggregateKind::Tensor, vec![]),
        construct(
            4,
            data_list,
            MirAggregateKind::Array,
            list_items(&case.fill_data),
        ),
        construct(
            5,
            shape_list,
            MirAggregateKind::Array,
            list_items(
                &case
                    .fill_shape
                    .iter()
                    .map(|extent| MirConstant::Int(*extent))
                    .collect::<Vec<_>>(),
            ),
        ),
        call(
            Some(place(3)),
            MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
            vec![
                MirOperand::Place(place(3)),
                MirOperand::Place(place(4)),
                MirOperand::Place(place(5)),
            ],
            fill_tensor,
        ),
        // The bound fill owns fresh storage; the dropped statement writes the
        // receiver's existing cells in place.
        call(
            Some(place(6)),
            MirIntrinsic::Collection(MirCollectionOp::TensorFill),
            vec![MirOperand::Place(place(0)), MirOperand::Place(place(3))],
            receiver,
        ),
        nota(MirOperand::Place(place(6)), unit),
        // A bound result must leave the original receiver untouched.
        nota(MirOperand::Place(place(0)), unit),
        call(
            None,
            MirIntrinsic::Collection(MirCollectionOp::TensorFill),
            vec![MirOperand::Place(place(0)), MirOperand::Place(place(3))],
            receiver,
        ),
        nota(MirOperand::Place(place(0)), unit),
    ];
    let locals = [
        receiver,
        shape_list,
        float,
        fill_tensor,
        data_list,
        shape_list,
        receiver,
    ]
    .into_iter()
    .zip(0..)
    .map(|(ty, id)| MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: false,
        span: span(),
    })
    .collect();
    (
        MirProgram {
            functions: vec![function(
                1,
                vec![],
                locals,
                vec![],
                vec![block(0, statements, MirTerminatorKind::Return(None))],
                unit,
            )],
        },
        take_table(types),
    )
}

/// The row broadcast that expands a last-axis reduction executes on the linked
/// archive: a rank-one fill of extent two spreads its distinct cells across one
/// row each of a `[2, 3]` receiver, the bound fill owns fresh storage, the
/// dropped statement writes the receiver in place, and both results match the
/// independent shape-aware reference.
#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn host_tensor_fill_row_broadcast_expands_distinct_rows() {
    let case = FillRowCase {
        name: "row-broadcast",
        rows: 2,
        columns: 3,
        fill: [1.5, 2.5],
    };
    let mut types = TypeTable::new();
    let program = FillProgram {
        receiver_shape: vec![case.rows as i64, case.columns as i64],
        fill_data: case.fill.map(MirConstant::Float).to_vec(),
        fill_shape: vec![case.rows as i64],
        fill_scalar: MirConstant::Float(0.0),
    };
    let (program, types) = fill_row_program(&program, &mut types);
    let output = build_and_run_emitter(case.name, &program, &types, &mut Interner::new(), true);
    assert!(output.status.success(), "{}: {output:?}", case.name);
    assert!(output.stderr.is_empty(), "{}: {output:?}", case.name);
    let expected = dense_line(&fill_row_broadcast(case.rows, case.columns, &case.fill));
    let original = zero_dense_line(case.rows * case.columns);
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        format!("{expected}{original}{expected}"),
        "{}: bound fill is fresh and dropped fill mutates the receiver",
        case.name
    );
}

/// A rank-zero fill tensor expands across a rank-one receiver; a zero-sized
/// last axis must also produce an empty result without indexing the source.
#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn host_tensor_fill_row_broadcast_rank_one_and_empty_axis() {
    for (name, receiver_shape, fill_shape, fill_data) in [
        ("rank-one", vec![4], vec![], vec![3.5]),
        ("empty-axis", vec![2, 0], vec![2], vec![1.5, 2.5]),
    ] {
        let columns = usize::try_from(*receiver_shape.last().expect("receiver has an axis"))
            .expect("nonnegative last axis");
        let rows = receiver_shape[..receiver_shape.len() - 1]
            .iter()
            .map(|extent| usize::try_from(*extent).expect("nonnegative prefix"))
            .product();
        let reference = fill_row_broadcast(rows, columns, &fill_data);
        let mut types = TypeTable::new();
        let initial = zero_dense_line(
            receiver_shape
                .iter()
                .map(|extent| usize::try_from(*extent).expect("nonnegative shape"))
                .product(),
        );
        let program = FillProgram {
            receiver_shape,
            fill_data: fill_data.into_iter().map(MirConstant::Float).collect(),
            fill_shape,
            fill_scalar: MirConstant::Float(0.0),
        };
        let (program, types) = fill_row_program(&program, &mut types);
        let output = build_and_run_emitter(name, &program, &types, &mut Interner::new(), true);
        assert!(output.status.success(), "{name}: {output:?}");
        assert!(output.stderr.is_empty(), "{name}: {output:?}");
        let expected = dense_line(&reference);
        assert_eq!(
            String::from_utf8_lossy(&output.stdout),
            format!("{expected}{initial}{expected}")
        );
    }
}

#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn host_tensor_fill_row_broadcast_rank_three_prefix() {
    let fill = [1.5, 2.5, 3.5, 4.5, 5.5, 6.5];
    let name = "rank-three-prefix";
    let receiver_shape = vec![2, 3, 4];
    let rows = receiver_shape[..receiver_shape.len() - 1]
        .iter()
        .map(|extent| usize::try_from(*extent).expect("nonnegative prefix"))
        .product();
    let columns = usize::try_from(*receiver_shape.last().expect("receiver has an axis"))
        .expect("nonnegative last axis");
    let mut types = TypeTable::new();
    let program = FillProgram {
        receiver_shape,
        fill_data: fill.into_iter().map(MirConstant::Float).collect(),
        fill_shape: vec![2, 3],
        fill_scalar: MirConstant::Float(0.0),
    };
    let (program, types) = fill_row_program(&program, &mut types);
    let output = build_and_run_emitter(name, &program, &types, &mut Interner::new(), true);
    assert!(output.status.success(), "{name}: {output:?}");
    assert!(output.stderr.is_empty(), "{name}: {output:?}");
    let expected = dense_line(&fill_row_broadcast(rows, columns, &fill));
    let original = zero_dense_line(24);
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        format!("{expected}{original}{expected}")
    );
}

/// An incompatible fill shape traps the broadcast: a wrong prefix extent and a
/// same-rank fill both refuse with the shared broadcast mismatch text.
#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn host_tensor_fill_row_broadcast_rejects_incompatible_row_shapes() {
    for (name, receiver_shape, fill_data, fill_shape) in [
        (
            "prefix-extent-mismatch",
            vec![2, 3],
            vec![1.5, 2.5, 3.5],
            vec![3],
        ),
        (
            "rank-mismatch",
            vec![2, 3],
            vec![1.5, 2.5, 3.0, 4.0, 5.0, 6.0],
            vec![2, 3],
        ),
        (
            "rank-three-prefix-permutation",
            vec![2, 3, 4],
            vec![1.5, 2.5, 3.0, 4.0, 5.0, 6.0],
            vec![3, 2],
        ),
    ] {
        let mut types = TypeTable::new();
        let program = FillProgram {
            receiver_shape,
            fill_data: fill_data.into_iter().map(MirConstant::Float).collect(),
            fill_shape,
            fill_scalar: MirConstant::Float(0.0),
        };
        let (program, types) = fill_row_program(&program, &mut types);
        let output = build_and_run_emitter(name, &program, &types, &mut Interner::new(), true);
        assert!(
            !output.status.success(),
            "{name}: an incompatible fill shape must not pass: {output:?}"
        );
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("tensor broadcast shape mismatch"),
            "{name}: the trap names the broadcast mismatch: {output:?}"
        );
    }
}

/// Scalar fill stays scalar on the linked archive: a bound fill spreads one
/// float across a rank-two receiver, and a dropped integer fill rewrites a
/// rank-one tensor whose storage came from `TensorFromFlat`.
#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn host_tensor_fill_row_broadcast_and_scalar_fill_modes() {
    let mut types = TypeTable::new();
    let float_id = types.primitive(Primitive::Float);
    let integer_id = types.primitive(Primitive::Int);
    let two = types.intern_index(radix_types::IndexExpr::Literal(2));
    let three = types.intern_index(radix_types::IndexExpr::Literal(3));
    let rank_two = types.intern_index(radix_types::IndexExpr::Tuple(vec![two, three]));
    let rank_one = types.intern_index(radix_types::IndexExpr::Literal(4));
    let receiver = MirType::semantic(types.intern(Type::Tensor(float_id, rank_two)));
    let int_tensor = MirType::semantic(types.intern(Type::Tensor(integer_id, rank_one)));
    let shape_list = MirType::semantic(types.array(integer_id));
    let data_list = MirType::semantic(types.array(integer_id));
    let float = MirType::semantic(float_id);
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let place = |id| MirPlace::local(MirLocalId(id));
    let construct = |id, ty, kind, items| {
        statement(MirStatementKind::Construct {
            destination: place(id),
            aggregate: MirAggregate {
                kind,
                ty,
                fields: MirAggregateFields::Ordered(items),
            },
        })
    };
    let call = |destination: Option<MirPlace>,
                intrinsic: MirIntrinsic,
                args: Vec<MirOperand>,
                return_ty: MirType| {
        statement(MirStatementKind::RuntimeCall {
            destination,
            call: MirRuntimeCall {
                intrinsic,
                args,
                return_ty,
            },
        })
    };
    let statements = vec![
        construct(0, receiver, MirAggregateKind::Tensor, vec![]),
        construct(
            1,
            shape_list,
            MirAggregateKind::Array,
            vec![
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(2))),
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(3))),
            ],
        ),
        assign(
            place(2),
            0,
            float,
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(0.0))),
        ),
        call(
            Some(place(0)),
            MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
            vec![
                MirOperand::Place(place(0)),
                MirOperand::Place(place(2)),
                MirOperand::Place(place(1)),
            ],
            receiver,
        ),
        assign(
            place(2),
            1,
            float,
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(7.5))),
        ),
        call(
            Some(place(3)),
            MirIntrinsic::Collection(MirCollectionOp::TensorFill),
            vec![MirOperand::Place(place(0)), MirOperand::Place(place(2))],
            receiver,
        ),
        nota(MirOperand::Place(place(3)), unit),
        construct(4, int_tensor, MirAggregateKind::Tensor, vec![]),
        construct(
            5,
            data_list,
            MirAggregateKind::Array,
            vec![
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(1))),
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(2))),
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(3))),
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(4))),
            ],
        ),
        construct(
            6,
            shape_list,
            MirAggregateKind::Array,
            vec![MirAggregateItem::Operand(MirOperand::Constant(
                MirConstant::Int(4),
            ))],
        ),
        call(
            Some(place(4)),
            MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
            vec![
                MirOperand::Place(place(4)),
                MirOperand::Place(place(5)),
                MirOperand::Place(place(6)),
            ],
            int_tensor,
        ),
        assign(
            place(7),
            2,
            MirType::semantic(integer_id),
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(9))),
        ),
        call(
            None,
            MirIntrinsic::Collection(MirCollectionOp::TensorFill),
            vec![MirOperand::Place(place(4)), MirOperand::Place(place(7))],
            int_tensor,
        ),
        nota(MirOperand::Place(place(4)), unit),
    ];
    let locals = [
        receiver,
        shape_list,
        float,
        receiver,
        int_tensor,
        data_list,
        shape_list,
        MirType::semantic(integer_id),
    ]
    .into_iter()
    .zip(0..)
    .map(|(ty, id)| MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: false,
        span: span(),
    })
    .collect();
    let program = MirProgram {
        functions: vec![function(
            1,
            vec![],
            locals,
            vec![],
            vec![block(0, statements, MirTerminatorKind::Return(None))],
            unit,
        )],
    };
    let output = build_and_run_emitter(
        "tensor-scalar-fill",
        &program,
        &types,
        &mut Interner::new(),
        true,
    );
    assert!(output.status.success(), "scalar fill: {output:?}");
    assert!(output.stderr.is_empty(), "scalar fill: {output:?}");
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        format!(
            "[{}]\n[9, 9, 9, 9]\n",
            ["7.5", "7.5", "7.5", "7.5", "7.5", "7.5"].join(", ")
        ),
        "bound rank-two float fill and dropped rank-one integer fill"
    );
}
