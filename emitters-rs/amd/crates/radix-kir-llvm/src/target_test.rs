//! Source-level checks for the GPU target hooks.

use crate::target::{AmdgcnArch, Axis, GpuTarget, WorkItem, WorkgroupSize};

const WG: WorkgroupSize = WorkgroupSize { x: 16, y: 8, z: 1 };

const AMD: GpuTarget = GpuTarget::Amdgcn(AmdgcnArch::Gfx942);

#[test]
fn nvptx_spells_what_the_cuda_path_always_wrote() {
    let target = GpuTarget::Nvptx;
    assert_eq!(target.module_preamble(), None);
    assert_eq!(
        target.work_item("%faber.tid", WorkItem::ThreadId, Axis::X),
        "%faber.tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()"
    );
    assert_eq!(
        target.work_item("%n", WorkItem::WorkgroupSize, Axis::Y),
        "%n = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()"
    );
    assert_eq!(
        target.work_item("%c", WorkItem::WorkgroupId, Axis::Z),
        "%c = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.z()"
    );
    assert_eq!(target.barrier(), "call void @llvm.nvvm.barrier0()");
    assert_eq!(
        target.kernel_define("k", "ptr addrspace(1) %b0", WG),
        "define void @k(ptr addrspace(1) %b0) {"
    );
    assert_eq!(
        target.private_alloca("%slot", "float"),
        "%slot = alloca float"
    );
    let register_order: Vec<String> = target.register_declarations();
    assert_eq!(
        register_order[0],
        "declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()"
    );
    assert_eq!(
        register_order[1],
        "declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()"
    );
    assert_eq!(
        register_order[2],
        "declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()"
    );
    assert_eq!(register_order[9], "declare void @llvm.nvvm.barrier0()");
    let ir = "entry:\n  %a = alloca i32\n  %b = alloca float, align 4\n";
    assert_eq!(target.lower_private_memory(ir), ir);
    assert_eq!(target.unlowered_private_memory(ir), None);
}

#[test]
fn amdgcn_writes_kernels_in_its_own_convention() {
    assert_eq!(
        AMD.kernel_define("k", "ptr addrspace(1) %b0", WG),
        "define amdgpu_kernel void @k(ptr addrspace(1) %b0) #0 \"amdgpu-flat-work-group-size\"=\"1,128\" {"
    );
    let marking = AMD
        .kernel_marking(&[("k".to_owned(), WG)])
        .expect("a kernel is marked");
    assert!(marking.contains("attributes #0 = {"));
    assert!(marking.contains("\"target-cpu\"=\"gfx942\""));
    assert!(!marking.contains("amdgpu-flat-work-group-size"));
    assert!(!marking.contains("nvvm"));
    assert_eq!(AMD.kernel_marking(&[]), None);
    let preamble = AMD
        .module_preamble()
        .expect("an AMD module names its triple");
    assert!(preamble.contains("target triple = \"amdgcn-amd-amdhsa\""));
    assert!(preamble.contains("-A5-"), "allocas live in addrspace(5)");
}

#[test]
fn amdgcn_reads_the_workgroup_size_from_the_dispatch_packet() {
    let text = AMD.work_item("%n", WorkItem::WorkgroupSize, Axis::Y);
    assert!(text.contains("@llvm.amdgcn.dispatch.ptr()"));
    assert!(
        text.contains("i64 6"),
        "workgroup_size_y is at byte 6: {text}"
    );
    assert!(text.ends_with("%n = zext i16 %n.narrow to i32"));
    assert_eq!(
        AMD.work_item("%t", WorkItem::ThreadId, Axis::Z),
        "%t = call i32 @llvm.amdgcn.workitem.id.z()"
    );
    assert_eq!(
        AMD.work_item("%c", WorkItem::WorkgroupId, Axis::X),
        "%c = call i32 @llvm.amdgcn.workgroup.id.x()"
    );
}

#[test]
fn amdgcn_barrier_carries_the_memory_ordering() {
    let barrier = AMD.barrier();
    let release = barrier.find("release").expect("release fence");
    let wait = barrier.find("@llvm.amdgcn.s.barrier").expect("barrier");
    let acquire = barrier.find("acquire").expect("acquire fence");
    assert!(release < wait && wait < acquire, "{barrier}");
}

#[test]
fn amdgcn_stack_slots_live_in_private_memory_behind_a_flat_pointer() {
    assert_eq!(
        AMD.private_alloca("%slot", "[3 x i64], align 8"),
        "%slot.private = alloca [3 x i64], align 8, addrspace(5)\n  %slot = addrspacecast ptr addrspace(5) %slot.private to ptr"
    );
    assert_eq!(
        AMD.private_alloca("%\"odd name\"", "i32"),
        "%\"odd name.private\" = alloca i32, addrspace(5)\n  %\"odd name\" = addrspacecast ptr addrspace(5) %\"odd name.private\" to ptr"
    );
    let ir = "define void @f() {\nentry:\n  %a = alloca i32\n  store i32 0, ptr %a\n    %b = alloca float\n  ret void\n}\n";
    let lowered = AMD.lower_private_memory(ir);
    assert_eq!(lowered.matches("addrspace(5)").count(), 4);
    assert!(
        lowered.contains("  store i32 0, ptr %a\n"),
        "uses are untouched"
    );
    assert!(lowered.contains("    %b.private = alloca float, addrspace(5)\n  %b = addrspacecast"));
    assert_eq!(AMD.unlowered_private_memory(&lowered), None);
    assert_eq!(
        AMD.unlowered_private_memory(ir).as_deref(),
        Some("%a = alloca i32")
    );
}

#[test]
fn the_gfx_name_selects_the_architecture() {
    assert_eq!(AmdgcnArch::from_name("gfx942"), Some(AmdgcnArch::Gfx942));
    assert_eq!(AmdgcnArch::from_name("gfx90a"), None);
    assert_eq!(AmdgcnArch::Gfx942.name(), "gfx942");
    assert_eq!(GpuTarget::default(), GpuTarget::Nvptx);
}

#[test]
fn amd_architecture_facts_have_kir_type_identity_and_unchanged_emission() {
    let arch: radix_kir::target::AmdgcnArch = AmdgcnArch::Gfx942;
    let target = radix_kir::Target::amdgcn_gfx942();
    assert_eq!(target.id, arch.target_id());
    assert_eq!(target.max_workgroup, arch.max_workgroup());
    assert_eq!(
        AMD.kernel_marking(&[("k".to_owned(), WG)]).unwrap(),
        "attributes #0 = { nounwind \"denormal-fp-math-f32\"=\"ieee,ieee\" \"target-cpu\"=\"gfx942\" \"target-features\"=\"+wavefrontsize64\" }\n"
    );
}

#[test]
fn nvptx_limits_each_axis_from_each_plan() {
    let marking = GpuTarget::Nvptx
        .kernel_marking(&[
            ("tile".to_owned(), WG),
            ("row".to_owned(), WorkgroupSize { x: 256, y: 1, z: 1 }),
        ])
        .unwrap();
    for (kernel, axis, size) in [
        ("tile", 'x', 16),
        ("tile", 'y', 8),
        ("tile", 'z', 1),
        ("row", 'x', 256),
        ("row", 'y', 1),
        ("row", 'z', 1),
    ] {
        assert!(
            marking.contains(&format!("ptr @{kernel}, !\"maxntid{axis}\", i32 {size}")),
            "{marking}"
        );
    }
}

#[test]
#[ignore = "toolchain test: compiles the emitted occupancy attributes for NVPTX and AMDGCN"]
fn planned_workgroups_compile_for_both_gpu_targets() {
    use std::process::Command;
    let directory = tempfile::tempdir().unwrap();
    for target in [GpuTarget::Nvptx, AMD] {
        let entries = [
            ("tile".to_owned(), WG),
            ("row".to_owned(), WorkgroupSize { x: 64, y: 1, z: 1 }),
        ];
        let mut source = target.module_preamble().unwrap_or_default();
        for (name, workgroup) in &entries {
            source.push_str(&target.kernel_define(
                name,
                "ptr addrspace(1) noalias readonly %input, ptr addrspace(1) noalias %output",
                *workgroup,
            ));
            source.push_str("\nentry:\n  %x = load float, ptr addrspace(1) %input\n  store float %x, ptr addrspace(1) %output\n  ret void\n}\n");
        }
        source.push_str(&target.kernel_marking(&entries).unwrap());
        let path = directory.path().join("kernels.ll");
        std::fs::write(&path, &source).unwrap();
        let result = match target {
            GpuTarget::Nvptx => Command::new("clang")
                .args([
                    "--target=nvptx64-nvidia-cuda",
                    "-march=sm_80",
                    "--cuda-feature=+ptx87",
                    "-S",
                    "-O2",
                    "-fno-slp-vectorize",
                    "-x",
                    "ir",
                    "-o",
                    "-",
                ])
                .arg(&path)
                .output(),
            GpuTarget::Amdgcn(_) => Command::new("llc")
                .args([
                    "-mtriple=amdgcn-amd-amdhsa",
                    "-mcpu=gfx942",
                    "-filetype=obj",
                    "-o",
                ])
                .arg(directory.path().join("kernels.o"))
                .arg(&path)
                .output(),
        }
        .unwrap();
        assert!(
            result.status.success(),
            "{target:?}: {}\n{source}",
            String::from_utf8_lossy(&result.stderr)
        );
        if target == GpuTarget::Nvptx {
            let ptx = String::from_utf8(result.stdout).unwrap();
            assert!(ptx.contains(".maxntid 16, 8, 1"), "{ptx}");
            assert!(ptx.contains(".maxntid 64, 1, 1"), "{ptx}");
        }
    }
}
