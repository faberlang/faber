//! The opt-in direct AMDGCN producer at the materialization seam: a class
//! program's HSACO is the module as printed, with no `clang` and no `ld.lld`,
//! and a construct the producer does not serve is a refusal by name that
//! publishes no class of its list.

use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
use radix_kir::param::Access;
use radix_kir::{KernelTier, Launch, ScalarType, Size, Target};
use radix_kir_lower::RefusalClass;

use super::{
    ModuleSink, print_class_into, print_for, print_programs_classified, printer_built,
    wire_class_list,
};

fn staged(k: KernelBuilder) -> radix_kir::Program {
    let target = Target::amdgcn_gfx942();
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    p.build()
}

/// `y[tid] = x[tid] + z[tid]`: the lane-indexed subset the direct producer serves.
fn lane_add() -> radix_kir::Program {
    let mut k = KernelBuilder::new("k");
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let z = k.buffer("z", ScalarType::F32, Access::Read);
    let y = k.buffer("y", ScalarType::F32, Access::Write);
    k.store(
        y.at(expr::thread_x()),
        expr::add(x.load(expr::thread_x()), z.load(expr::thread_x())),
    );
    staged(k)
}

/// A copy at a group index: outside the subset, so the direct producer refuses it.
fn group_copy() -> radix_kir::Program {
    let mut k = KernelBuilder::new("k");
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let y = k.buffer("y", ScalarType::F32, Access::Write);
    let group = radix_kir::ir::Expr::GroupId(radix_kir::ir::Axis::Y);
    k.store(y.at(group.clone()), x.load(group));
    staged(k)
}

/// An empty directory is the whole `PATH` while this lives: no `clang` and no
/// `ld.lld` can be found, by name or otherwise.
struct WithoutPathTools {
    path: Option<std::ffi::OsString>,
}

impl WithoutPathTools {
    fn new() -> Self {
        let nowhere = std::env::temp_dir().join(format!("faber-empty-path-{}", std::process::id()));
        std::fs::create_dir_all(&nowhere).expect("an empty directory");
        let path = std::env::var_os("PATH");
        // SAFETY: a test-only environment write, restored by `Drop`.
        unsafe { std::env::set_var("PATH", &nowhere) };
        Self { path }
    }
}

impl Drop for WithoutPathTools {
    fn drop(&mut self) {
        // SAFETY: restores the `PATH` this guard replaced.
        unsafe {
            match &self.path {
                Some(path) => std::env::set_var("PATH", path),
                None => std::env::remove_var("PATH"),
            }
        }
    }
}

#[test]
fn the_direct_producer_is_the_amdgcn_printer_of_this_build() {
    let _emitter = crate::device_kernels_amd::replay::enter();
    let target = Target::amdgcn_gfx942();
    assert!(printer_built(&target));
    let printed = print_for(&lane_add(), &target).expect("the direct producer prints");
    assert!(
        printed.artifact.text().is_none(),
        "the artifact is the HSACO, not LLVM IR text"
    );
}

#[test]
fn a_lane_add_materializes_its_hsaco_without_any_external_toolchain() {
    let _emitter = crate::device_kernels_amd::replay::enter();
    let target = Target::amdgcn_gfx942();
    let program = lane_add();
    let _no_tools = WithoutPathTools::new();
    let mut sink = ModuleSink::default();
    let (record, index) = print_class_into(&program, &target, &mut sink, None)
        .expect("the direct producer materializes the class");
    assert_eq!(index, 0, "the class is the sink's one module");
    let (modules, _) = sink.finish().expect("finish module sink");
    assert_eq!(modules.len(), 1);
    let module = &modules[0];
    assert!(
        module.source().starts_with(b"\x7fELF"),
        "an ELF code object, not IR text: {:?}",
        String::from_utf8_lossy(&module.source()[..40.min(module.source().len())])
    );
    assert_eq!(record.stages.len(), 1);
    let entry = &record.stages[0].entry;
    assert_eq!(module.entries(), std::slice::from_ref(entry));
    assert!(
        module
            .source()
            .windows(entry.len())
            .any(|w| w == entry.as_bytes()),
        "the code object names its entry {entry}"
    );

    // The dry sink checks and records the same class and materializes nothing.
    let mut dry = ModuleSink::dry();
    let (dry_record, dry_index) =
        print_class_into(&program, &target, &mut dry, None).expect("the dry class records");
    assert_eq!(dry_record, record);
    assert_eq!(dry_index, 0);
    assert!(
        dry.finish().expect("finish dry sink").0.is_empty(),
        "a dry sink keeps no module"
    );
}

#[test]
fn a_construct_the_direct_producer_refuses_fails_closed_and_publishes_nothing() {
    let _emitter = crate::device_kernels_amd::replay::enter();
    let target = Target::amdgcn_gfx942();
    let refused = print_class_into(&group_copy(), &target, &mut ModuleSink::default(), None)
        .expect_err("the direct producer refuses the class");
    assert_eq!(refused.class, RefusalClass::NotYet);
    assert!(
        refused.reason.contains("GroupId(Y) is not implemented"),
        "the refusal names the construct, not a toolchain: {}",
        refused.reason
    );

    // A list is whole or nothing: the class before the refused one is withdrawn too.
    let mut sink = ModuleSink::default();
    let error = print_programs_classified(&[lane_add(), group_copy()], &target, &mut sink, None)
        .expect_err("the list fails on its refused class");
    assert_eq!(error.class, RefusalClass::NotYet);
    assert_eq!(error.reason, refused.reason);
    assert!(
        sink.finish().expect("finish module sink").0.is_empty(),
        "no module of the unpublished list is left for the session"
    );
}

/// A class list the direct producer refuses is no builder defect: as in the launch
/// path, the kernel has no list on that target and is refused by name at the call.
#[test]
fn a_refused_class_list_has_no_wire_list_and_is_not_a_defect() {
    let _emitter = crate::device_kernels_amd::replay::enter();
    let target = Target::amdgcn_gfx942();
    assert!(
        wire_class_list(&[group_copy()], &target, "k")
            .expect("not a defect")
            .is_none()
    );
    let [first, refused] = [lane_add(), group_copy()];
    assert!(
        wire_class_list(&[first.clone(), refused], &target, "k")
            .expect("not a defect")
            .is_none(),
        "a list is whole or nothing"
    );
    let list = wire_class_list(&[first], &target, "k")
        .expect("the lane add lists")
        .expect("the lane add has a list");
    assert_eq!(list.classes.len(), 1);
    assert_eq!(list.classes[0].target, target.id);
}

#[test]
fn bool_scalar_refusal_keeps_device_diagnostic_and_names() {
    let _emitter = crate::device_kernels_amd::replay::enter();
    let target = Target::amdgcn_gfx942();
    let mut k = KernelBuilder::new("choose");
    let flag = k.scalar("negate", ScalarType::Bool);
    let out = k.buffer("out", ScalarType::Bool, Access::Write);
    k.store(out.at(expr::thread_x()), flag);
    let refused = print_class_into(&staged(k), &target, &mut ModuleSink::default(), None)
        .expect_err("the direct producer has no scalar ABI");
    assert_eq!(refused.class, RefusalClass::NotYet);
    assert!(refused.reason.contains("negate"));
    assert!(refused.reason.contains(&target.id.to_string()));
    let error = radix_device_core::error::HostError::device_not_yet(refused.reason);
    assert_eq!(
        error.code,
        radix_device_core::error::E_DEVICE_UNSUPPORTED_NOT_YET
    );
    let diagnostic = radix::module::diagnostics::Diagnostic::from_id_bridged_with_message(
        radix::module::diagnostics::DiagnosticId::PackageBuildFailed,
        error.message,
    )
    .with_arg("issue", error.code);
    assert_eq!(diagnostic.code, Some("E0479"));
}
