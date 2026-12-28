use super::check_bindings;
use crate::package::FailureRendering;
use crate::package::clif_device::{DefaultKernelRoute, run_default_kernel_package};
use crate::package::clif_jit::EngineBanner;
use crate::package::mir::CpuDeviceShape;
use radix::module::codegen::Target as CodegenTarget;
use radix::module::driver::Config;
use radix::module::semantic::{Type, TypeTable};
use radix::program::mir::DeviceSelection;
use radix::services::DiagnosticMode;
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::param::Access;
use radix_kir::{KernelTier, Launch, Program, ScalarType, Size, Target};
use radix_kir_lower::device_plan_compiler::LibraryOperation;
use radix_kir_lower::device_program::{
    Binding, BufferId, BufferIdentity, BufferLifetime, BufferRole, BufferVersion, DeviceResource,
    KernelLaunchPlan, KernelUnit,
};
use radix_kir_lower::kernel_plan::CollectionKernelPlan;
use radix_mir::abi::{
    MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind,
    MirKernelResourceRole, MirKernelSignature, MirKernelWorkgroupCount, MirWorkgroupSize,
    RUNTIME_SHAPED_ELEMENT_COUNT,
};
use radix_mir::layout::MirTensorStorageLayout;
use radix_mir::{MirFunctionId, MirType};
use radix_types::{FloatPolicy, NumericWidth, Primitive};
use std::path::PathBuf;
use std::process::{Command, Output};

fn make_unit_and_sig(
    in_ty: radix_types::TypeId,
    in_shape: Option<Vec<u64>>,
    in_count: u64,
    in_unit_access: MirKernelResourceAccess,
    in_sig_access: MirKernelResourceAccess,
    out_ty: radix_types::TypeId,
    out_shape: Option<Vec<u64>>,
    out_count: u64,
) -> (KernelUnit, MirKernelSignature) {
    let unit = KernelUnit {
        function: MirFunctionId(1),
        entry: "k".to_owned(),
        library_operation: LibraryOperation::Generated,
        plan: CollectionKernelPlan::LaneGrid {
            source_resource: Some(0),
            rank: 1,
            nested_workgroup: None,
            group_outer_axes: None,
            head_axes: Vec::new(),
        },
        resources: vec![
            DeviceResource {
                buffer: BufferIdentity {
                    id: BufferId(0),
                    name: "b0".to_owned(),
                    role: BufferRole::Input,
                    storage: MirTensorStorageLayout::DeviceHandle,
                    lifetime: BufferLifetime::PerProgram,
                },
                version: BufferVersion {
                    version: 1,
                    element_ty: MirType::semantic(in_ty),
                    element_count: in_count,
                    shape: in_shape,
                    reduced_projection: None,
                },
                binding: Binding {
                    group: 0,
                    binding: 0,
                },
                access: in_unit_access,
            },
            DeviceResource {
                buffer: BufferIdentity {
                    id: BufferId(1),
                    name: "b1".to_owned(),
                    role: BufferRole::Output,
                    storage: MirTensorStorageLayout::DeviceHandle,
                    lifetime: BufferLifetime::PerProgram,
                },
                version: BufferVersion {
                    version: 1,
                    element_ty: MirType::semantic(out_ty),
                    element_count: out_count,
                    shape: out_shape,
                    reduced_projection: None,
                },
                binding: Binding {
                    group: 0,
                    binding: 1,
                },
                access: MirKernelResourceAccess::ReadWrite,
            },
        ],
        launch: KernelLaunchPlan {
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 2, y: 1, z: 1 },
            workgroup_count: MirKernelWorkgroupCount { x: 2, y: 1, z: 1 },
        },
    };
    let sig = MirKernelSignature {
        function: MirFunctionId(1),
        input: MirKernelResource {
            group: 0,
            binding: 0,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Input,
            access: in_sig_access,
            element_ty: MirType::semantic(in_ty),
            element_count: in_count,
            source_local: None,
            source_name: None,
            reduced_projection: None,
            class_origin: None,
        },
        extra_inputs: Vec::new(),
        output: MirKernelResource {
            group: 0,
            binding: 1,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Output,
            access: MirKernelResourceAccess::ReadWrite,
            element_ty: MirType::semantic(out_ty),
            element_count: out_count,
            source_local: None,
            source_name: None,
            reduced_projection: None,
            class_origin: None,
        },
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 2, y: 1, z: 1 },
    };
    (unit, sig)
}

fn make_program(
    b0_cell: ScalarType,
    b0_access: Access,
    b1_cell: ScalarType,
    b1_access: Access,
) -> Program {
    let target = Target::cranelift();
    let mut pb = ProgramBuilder::new("k", &target, KernelTier::Default);
    let mut kb = KernelBuilder::new("k");
    kb.lane_domain();
    let _ = kb.buffer("b0", b0_cell, b0_access);
    let _ = kb.buffer("b1", b1_cell, b1_access);
    pb.stage(kb.finish(), Launch::linear(Size::lit(2), Size::lit(1)));
    pb.build()
}

#[test]
fn check_bindings_admits_writable_trapping_f32_and_read_only_signed24() {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let trapping_f32 = types.intern(Type::PolicyFloat(FloatPolicy::Trapping, NumericWidth::F32));
    let signed_24 = types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(24));
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);

    // Writable tensor<trapping<f32>, [2]> output.
    let (unit, sig) = make_unit_and_sig(
        f32_ty,
        Some(vec![2]),
        2,
        MirKernelResourceAccess::Read,
        MirKernelResourceAccess::Read,
        trapping_f32,
        Some(vec![2]),
        2,
    );
    let program = make_program(
        ScalarType::F32,
        Access::Read,
        ScalarType::F32,
        Access::ReadWrite,
    );
    check_bindings(&unit, &sig, &program, &types)
        .expect("writable tensor<trapping<f32>, [2]> must bind as f32");

    // Read-only static tensor<signed[24], [2]> input.
    let (unit, sig) = make_unit_and_sig(
        signed_24,
        Some(vec![2]),
        2,
        MirKernelResourceAccess::Read,
        MirKernelResourceAccess::Read,
        i32_ty,
        Some(vec![2]),
        2,
    );
    let program = make_program(
        ScalarType::U32,
        Access::Read,
        ScalarType::I32,
        Access::ReadWrite,
    );
    check_bindings(&unit, &sig, &program, &types)
        .expect("read-only static tensor<signed[24], [2]> must bind as u32");

    // Read-only runtime-shaped tensor<signed[24], [N]> input.
    let (unit, sig) = make_unit_and_sig(
        signed_24,
        None,
        RUNTIME_SHAPED_ELEMENT_COUNT,
        MirKernelResourceAccess::Read,
        MirKernelResourceAccess::Read,
        i32_ty,
        None,
        RUNTIME_SHAPED_ELEMENT_COUNT,
    );
    check_bindings(&unit, &sig, &program, &types)
        .expect("read-only runtime tensor<signed[24], [N]> must bind as u32");
}

#[test]
fn check_bindings_admits_read_only_packed_float_and_rejects_writes() {
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    for format in [
        radix_types::FloatFormat::new(true, 4, 3).unwrap(),
        radix_types::FloatFormat::new(false, 8, 0).unwrap(),
    ] {
        let float = types.sized_numeric(Primitive::Float, NumericWidth::FloatBits(format));
        let (unit, sig) = make_unit_and_sig(
            float,
            Some(vec![2]),
            2,
            MirKernelResourceAccess::Read,
            MirKernelResourceAccess::Read,
            i32_ty,
            Some(vec![2]),
            2,
        );
        let program = make_program(
            ScalarType::U32,
            Access::Read,
            ScalarType::I32,
            Access::ReadWrite,
        );
        check_bindings(&unit, &sig, &program, &types).expect("packed float input");
        let bad = make_program(
            ScalarType::U32,
            Access::ReadWrite,
            ScalarType::I32,
            Access::ReadWrite,
        );
        assert!(
            check_bindings(&unit, &sig, &bad, &types)
                .unwrap_err()
                .contains("read-only")
        );
    }
}

#[test]
fn check_bindings_preserves_packed_read_only_and_type_mismatch_invariants() {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let signed_24 = types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(24));
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);

    // Writable KIR access on packed tensor<signed[24], [2]> is refused.
    let (unit, sig) = make_unit_and_sig(
        signed_24,
        Some(vec![2]),
        2,
        MirKernelResourceAccess::Read,
        MirKernelResourceAccess::Read,
        i32_ty,
        Some(vec![2]),
        2,
    );
    for bad_kir_access in [Access::Write, Access::ReadWrite] {
        let program = make_program(
            ScalarType::U32,
            bad_kir_access,
            ScalarType::I32,
            Access::ReadWrite,
        );
        let err = check_bindings(&unit, &sig, &program, &types)
            .expect_err("writable KIR packed buffer must be refused");
        assert!(err.contains("must be read-only"), "{err}");
    }

    // Writable MIR unit/signature access on packed tensor<signed[24], [2]> is refused.
    let ro_program = make_program(
        ScalarType::U32,
        Access::Read,
        ScalarType::I32,
        Access::ReadWrite,
    );
    for (unit_acc, sig_acc) in [
        (
            MirKernelResourceAccess::Write,
            MirKernelResourceAccess::Read,
        ),
        (
            MirKernelResourceAccess::Read,
            MirKernelResourceAccess::ReadWrite,
        ),
    ] {
        let (unit, sig) = make_unit_and_sig(
            signed_24,
            Some(vec![2]),
            2,
            unit_acc,
            sig_acc,
            i32_ty,
            Some(vec![2]),
            2,
        );
        let err = check_bindings(&unit, &sig, &ro_program, &types)
            .expect_err("writable MIR packed buffer must be refused");
        assert!(err.contains("must be read-only"), "{err}");
    }

    // Non-u32 KIR cell for packed tensor<signed[24], [2]> is refused.
    let wrong_cell = make_program(
        ScalarType::I32,
        Access::Read,
        ScalarType::I32,
        Access::ReadWrite,
    );
    let err = check_bindings(&unit, &sig, &wrong_cell, &types)
        .expect_err("non-u32 cell on packed buffer must be refused");
    assert!(err.contains("the dispatcher binds None"), "{err}");

    // Count-one scalar signed[24] (shape: None, element_count: 1) is not a packed word buffer.
    let (scalar_unit, scalar_sig) = make_unit_and_sig(
        signed_24,
        None,
        1,
        MirKernelResourceAccess::Read,
        MirKernelResourceAccess::Read,
        i32_ty,
        Some(vec![2]),
        2,
    );
    let err = check_bindings(&scalar_unit, &scalar_sig, &ro_program, &types)
        .expect_err("scalar signed[24] must not bind as packed u32 buffer");
    assert!(err.contains("the dispatcher binds None"), "{err}");

    // Mismatched u32 KIR cell on an f32 buffer stays refused.
    let (f32_unit, f32_sig) = make_unit_and_sig(
        f32_ty,
        Some(vec![2]),
        2,
        MirKernelResourceAccess::Read,
        MirKernelResourceAccess::Read,
        i32_ty,
        Some(vec![2]),
        2,
    );
    let err = check_bindings(&f32_unit, &f32_sig, &ro_program, &types)
        .expect_err("u32 cell on f32 buffer must be refused");
    assert!(err.contains("the dispatcher binds Some(F32)"), "{err}");
}

fn write_fab_case(name: &str, source: &str) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join(format!("{name}.fab"));
    std::fs::write(
        &path,
        format!("+++ toml\nlocale = \"en\"\n\n+++ faber\n{source}"),
    )
    .expect("write source");
    (dir, path)
}

fn exec_cpu_jit(name: &str, source: &str) {
    let (_dir, path) = write_fab_case(name, source);
    let config = Config::default().with_target(CodegenTarget::MirClif);
    let rendering = FailureRendering {
        mode: DiagnosticMode::Normal,
        pack: None,
    };
    let outcome = run_default_kernel_package(
        &config,
        &path,
        &[],
        DeviceSelection::Cpu,
        CpuDeviceShape::default(),
        false,
        EngineBanner::Quiet,
        None,
        &rendering,
        false,
        None,
        None,
    );
    match outcome {
        DefaultKernelRoute::NotClaimed => panic!("{name}: expected kernel package to run on CPU"),
        DefaultKernelRoute::PrepareFailed(diags)
        | DefaultKernelRoute::HostDeclined(diags)
        | DefaultKernelRoute::Deferred(diags)
        | DefaultKernelRoute::Refused(diags) => {
            panic!("{name}: CPU kernel route refused/failed: {diags:?}");
        }
    }
}

fn run_in_child(test_fn: &str, env_var: &str, mode: &str) -> Output {
    let full_name = format!(
        "{}::{test_fn}",
        module_path!().split_once("::").expect("crate module").1
    );
    Command::new(std::env::current_exe().expect("test executable"))
        .args(["--exact", &full_name, "--nocapture"])
        .env(env_var, mode)
        .output()
        .expect("run child test")
}

fn printed_lines(stdout: &str) -> Vec<&str> {
    stdout
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && *line != "running 1 test")
        .collect()
}

#[test]
fn writable_trapping_f32_tensor_runs_on_cpu_and_traps_on_non_finite_store() {
    const CHILD: &str = "FABER_CPU_KIR_TRAPPING_F32_CHILD";
    let finite_source = r#"import from "norma:console"

@ public
kernel k(tf32[2] a, mut tensor<trapping<f32>, [2]> o) → void {
    for from a at [i] thread lane let x {
        o[[i]] ← x ↦ trapping<f32>
    }
}

@ public
kernel k_dyn<size N>(tensor<f32, [N]> a, mut tensor<trapping<f32>, [N]> o) → void {
    for from a at [i] thread lane let x {
        o[[i]] ← x ↦ trapping<f32>
    }
}

main {
    let tf32[2] a ↤ [1.5, -2.25]
    mut tensor<trapping<f32>, [2]> o ← tensor<trapping<f32>, [2]> {}
    k(a, mut o)
    console.out ⇇ "§\n"(o[[0]])
    console.out ⇇ "§\n"(o[[1]])

    let size n ← 3
    let tensor<f32, [n]> b ↤ [0.25, -4.5, 8.0]
    mut tensor<trapping<f32>, [n]> out ← tensor<trapping<f32>, [n]> {}
    k_dyn(b, mut out)
    console.out ⇇ "§\n"(out[[0]])
    console.out ⇇ "§\n"(out[[1]])
    console.out ⇇ "§\n"(out[[2]])
}
"#;
    let inf_trap_source = r#"import from "norma:console"

@ public
kernel k(tf32[2] a, mut tensor<trapping<f32>, [2]> o) → void {
    for from a at [i] thread lane let x {
        o[[i]] ← (x * x) ↦ trapping<f32>
    }
}

main {
    let tf32[2] a ↤ [1.0, 3.0e38]
    mut tensor<trapping<f32>, [2]> o ← tensor<trapping<f32>, [2]> {}
    k(a, mut o)
    console.out ⇇ "§\n"(o[[1]])
}
"#;
    let nan_trap_source = r#"import from "norma:console"

@ public
kernel k(tf32[2] a, mut tensor<trapping<f32>, [2]> o) → void {
    for from a at [i] thread lane let x {
        o[[i]] ← (x ÷ x) ↦ trapping<f32>
    }
}

main {
    let tf32[2] a ↤ [1.0, 0.0]
    mut tensor<trapping<f32>, [2]> o ← tensor<trapping<f32>, [2]> {}
    k(a, mut o)
    console.out ⇇ "§\n"(o[[1]])
}
"#;
    if let Ok(mode) = std::env::var(CHILD) {
        match mode.as_str() {
            "finite" => exec_cpu_jit("trapping_f32_finite", finite_source),
            "inf" => exec_cpu_jit("trapping_f32_inf", inf_trap_source),
            "nan" => exec_cpu_jit("trapping_f32_nan", nan_trap_source),
            other => panic!("unexpected mode {other}"),
        }
        return;
    }

    let ok = run_in_child(
        "writable_trapping_f32_tensor_runs_on_cpu_and_traps_on_non_finite_store",
        CHILD,
        "finite",
    );
    let stdout = String::from_utf8_lossy(&ok.stdout);
    let stderr = String::from_utf8_lossy(&ok.stderr);
    assert!(
        ok.status.success(),
        "finite trapping<f32> CPU run failed ({:?}):\nstdout={stdout}\nstderr={stderr}",
        ok.status.code()
    );
    assert_eq!(
        printed_lines(&stdout),
        ["1.5", "-2.25", "0.25", "-4.5", "8.0"]
    );

    for mode in ["inf", "nan"] {
        let trap = run_in_child(
            "writable_trapping_f32_tensor_runs_on_cpu_and_traps_on_non_finite_store",
            CHILD,
            mode,
        );
        let stdout = String::from_utf8_lossy(&trap.stdout);
        let stderr = String::from_utf8_lossy(&trap.stderr);
        assert_eq!(
            trap.status.code(),
            Some(70),
            "{mode} trapping<f32> store must exit with device fault status 70:\nstdout={stdout}\nstderr={stderr}"
        );
        assert!(
            stderr.contains(faber_device_runtime::radix_device_core::error::E_DEVICE_KERNEL_FAULT)
                || stderr.lines().any(|line| line.starts_with("error[E0474]")),
            "{mode} trapping<f32> store must emit E0474 / E_DEVICE_KERNEL_FAULT:\nstderr={stderr}"
        );
        assert!(
            printed_lines(&stdout).is_empty(),
            "{mode} trapped run must not print output: stdout={stdout:?}"
        );
    }
}

#[test]
fn read_only_signed24_tensor_static_and_runtime_runs_on_cpu() {
    const CHILD: &str = "FABER_CPU_KIR_SIGNED24_CHILD";
    let source = r#"import from "norma:console"

@ public
kernel k_ro(tensor<signed[24], [2]> a, mut tensor<i32, [2]> o) → void {
    for from a at [i] thread lane let x {
        o[[i]] ← x ↦ i32
    }
}

@ public
kernel k_ro_dyn<size N>(tensor<signed[24], [N]> a, mut tensor<i32, [N]> o) → void {
    for from a at [i] thread lane let x {
        o[[i]] ← x ↦ i32
    }
}

main {
    mut tensor<signed[24], [2]> a ← tensor<signed[24], [2]> {}
    a[[0]] ← -8388608
    a[[1]] ← 8388607
    mut tensor<i32, [2]> o ← ti32[2] {}
    k_ro(a, mut o)
    console.out ⇇ "§\n"(o[[0]])
    console.out ⇇ "§\n"(o[[1]])

    let size n ← 5
    mut tensor<signed[24], [n]> b ← tensor<signed[24], [n]> {}
    b[[0]] ← -8388608
    b[[1]] ← -1
    b[[2]] ← 0
    b[[3]] ← 1
    b[[4]] ← 8388607
    mut tensor<i32, [n]> out ← ti32[n] {}
    k_ro_dyn(b, mut out)
    for exclusive 5 let i {
        console.out ⇇ "§\n"(out[[i]])
    }
}
"#;
    if std::env::var(CHILD).is_ok() {
        exec_cpu_jit("signed24_ro", source);
        return;
    }

    let ok = run_in_child(
        "read_only_signed24_tensor_static_and_runtime_runs_on_cpu",
        CHILD,
        "run",
    );
    let stdout = String::from_utf8_lossy(&ok.stdout);
    let stderr = String::from_utf8_lossy(&ok.stderr);
    assert!(
        ok.status.success(),
        "read-only signed[24] CPU run failed ({:?}):\nstdout={stdout}\nstderr={stderr}",
        ok.status.code()
    );
    assert_eq!(
        printed_lines(&stdout),
        ["-8388608", "8388607", "-8388608", "-1", "0", "1", "8388607"]
    );
}
