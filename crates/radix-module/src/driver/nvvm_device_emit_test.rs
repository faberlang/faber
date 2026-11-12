//! `--cuda-descriptor` llvm-text emit is the NVVM device module.
//!
//! Default llvm-text (no flag) stays the host-partition CPU stub. The CUDA
//! proof greps (`@nucleum device-entry`, `!nvvm.annotations`, `addrspace(1)`)
//! look at stdout of `radix emit -t llvm-text --cuda-descriptor`.

use super::compile;
use crate::codegen::Target;
use crate::driver::{Config, ModuleCompileRequest, Session};
use crate::test_support::test_session;

fn added_source() -> String {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference/kernel/cuda/addita-proof.fab");
    std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {}: {err}", path.display()))
}

fn nvvm_session() -> Session {
    Session::new(
        Config::default()
            .with_target(Target::MirLlvm)
            .with_dev_locale_root()
            .with_nvvm_device_module(),
    )
}

fn llvm_text(result: crate::CompileResult, label: &str) -> String {
    assert!(result.success(), "{label} compile failed: {:?}", result.diagnostics);
    let Some(crate::Output::LlvmText(output)) = result.output else {
        panic!("{label}: expected llvm-text output");
    };
    output.code
}

#[test]
fn llvm_text_default_added_stays_host_partition_stub() {
    let code = llvm_text(
        compile(
            &test_session(Target::MirLlvm),
            "addita.fab",
            &added_source(),
            ModuleCompileRequest::default(),
        ),
        "default llvm-text",
    );
    assert!(
        !code.contains("@nucleum device-entry"),
        "default llvm-text leaked the NVVM device module:\n{code}"
    );
    assert!(
        !code.contains("!nvvm.annotations"),
        "default llvm-text leaked NVVM annotations:\n{code}"
    );
    assert!(
        code.contains("__faber_program_entry_v1"),
        "default llvm-text lost the host-partition entry:\n{code}"
    );
}

fn assert_scan_host_regions(name: &str) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/keyword/scan")
        .join(format!("{name}.fab"));
    let source = std::fs::read_to_string(&path).expect("read scan corpus source");
    for target in [Target::MirLlvm, Target::MirLlvmHost] {
        let code = llvm_text(
            compile(
                &test_session(target),
                path.to_str().expect("UTF-8 scan corpus path"),
                &source,
                ModuleCompileRequest::default(),
            ),
            name,
        );
        assert!(
            code.contains(
                "define void @__faber_prepared_region_1(i64 %extent, i32 %member, ptr %arguments, ptr %result)"
            ),
            "{target:?}/{name}: named scan kernels retain their prepared region:\n{code}"
        );
        assert!(
            code.contains("call void @__faber_prepared_region_1(i64 "),
            "{target:?}/{name}: host calls use the prepared region:\n{code}"
        );
        assert!(
            !code.contains("!nvvm.annotations") && !code.contains("@nucleum device-entry"),
            "{target:?}/{name}: device bodies stay out of the host module:\n{code}"
        );
    }
}

#[test]
fn llvm_host_scan_callers_retain_named_entry_metadata() {
    assert_scan_host_regions("scan");
}

#[test]
fn llvm_host_grouped_scan_callers_retain_named_entry_metadata() {
    assert_scan_host_regions("grouped-and-descending");
}

#[test]
fn llvm_text_nvvm_flag_emits_added_device_module() {
    let code = llvm_text(
        compile(&nvvm_session(), "addita.fab", &added_source(), ModuleCompileRequest::default()),
        "nvvm llvm-text",
    );
    assert!(code.contains("@nucleum device-entry"), "missing @nucleum device-entry:\n{code}");
    assert!(code.contains("!nvvm.annotations"), "missing !nvvm.annotations:\n{code}");
    assert!(code.contains("addrspace(1)"), "missing addrspace(1) buffer params:\n{code}");
    assert!(
        !code.contains("__faber_program_entry_v1"),
        "NVVM device module gained a host entry:\n{code}"
    );
}

/// The same captured table is used by a scalar and a grouped reduction. Keys
/// have a checker proof; the data-dependent term read deliberately does not.
fn grid_helper_source(grouped: bool) -> String {
    let (result, store, group, call) = if grouped {
        (
            "tensor<f32, [3]>",
            "return",
            "per [keys[i]]",
            "let _ result ← table_sum(idx, keys, table)",
        )
    } else {
        ("void", "out[0] ←", "", "table_sum(idx, keys, table, mut out)")
    };
    let out = if grouped { "" } else { ", mut tensor<f32, [4]> out" };
    format!(
        "+++\nlocale = \"en\"\n+++\n\
         @ kernel\nfn look(tensor<f32, [4]> t, i32 k) → f32 {{ return t[[k]] }}\n\
         @ kernel\n@ public\n\
         fn table_sum<size N>(tensor<i32, [N]> idx, tensor<i32, [N]> keys, tensor<f32, [4]> table{out}) → {result} {{\n\
             {store} reduce via sum from idx at [i] {group} thread lane let k {{ return look(table, k) }}\n\
         }}\n\
         main {{\n\
             let _ idx ← [2, 3, 4] ↦ tensor<i32, [3]>\n\
             let _ keys ← [0, 1, 2] ↦ tensor<i32, [3]>\n\
             let _ table ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>\n\
             mut tensor<f32, [4]> out ← [0.0, 0.0, 0.0, 0.0] ↦ tensor<f32, [4]>\n\
             {call}\n\
         }}\n"
    )
}

fn helper_text<'a>(text: &'a str, suffix: &str) -> &'a str {
    let start = text
        .find(suffix)
        .unwrap_or_else(|| panic!("no {suffix} helper:\n{text}"));
    let rest = &text[start..];
    &rest[..rest.find("\n}\n").expect("helper closing brace")]
}

#[test]
fn nvvm_grid_term_helpers_guard_reads_and_return_before_the_access() {
    for grouped in [false, true] {
        let text = llvm_text(
            compile(
                &nvvm_session(),
                "grid-helper.fab",
                &grid_helper_source(grouped),
                ModuleCompileRequest::default(),
            ),
            "grid reduction helper",
        );
        let term = helper_text(&text, "_term(");
        let guard = term.find("icmp uge i64").expect("unsigned bounds compare");
        let access = term.find("getelementptr float").expect("table read");
        assert!(guard < access, "guard before the read:\n{term}");
        assert!(term.contains("fault.count"), "{term}");
        assert!(term.contains("cmpxchg ptr addrspace(1)"), "{term}");
        assert!(term.contains("%lane = trunc i64 %gr.fault.element to i32"), "{term}");
        assert!(term.contains("add i32 %lane, 1"), "lowest outer element wins: {term}");
        assert!(term.contains("ret float zeroinitializer"), "helper-local exit: {term}");
        assert!(!term.contains("ret void"), "{term}");
        assert!(text.contains("i64 %gr.g"), "outer element passed at the call: {text}");
        assert_eq!(text.matches("call void @llvm.nvvm.barrier0()").count(), 18, "{text}");
        if grouped {
            let key = helper_text(&text, "_group_key_0(");
            assert!(!key.contains("fault.compare"), "proven key read: {key}");
            assert!(!key.contains("cmpxchg"), "proven key read: {key}");
            assert!(!key.contains("gr.fault.element"), "no key fault inputs: {key}");
            assert!(term.contains("faber.fault.site.1."), "term slot follows key validity: {term}");
        }
    }
}

#[test]
#[cfg(feature = "mir-metal")]
fn metal_grid_key_helpers_use_the_checker_proof_even_with_a_guarded_term() {
    let text =
        crate::mir::test_support::compile_metal_text(&grid_helper_source(true)).expect("Metal grouped helper text");
    let key = helper_text(&text, "_group_0(");
    assert!(!key.contains("atomic_compare_exchange"), "proven key read: {key}");
    assert!(!key.contains("gr_fault_lane"), "no key fault inputs: {key}");
    assert!(!key.contains("_count"), "no key count: {key}");
    let term = helper_text(&text, "_term(");
    assert!(term.contains("atomic_compare_exchange"), "unproven term read: {term}");
    assert!(term.contains("gr_fault_lane + 1u"), "{term}");
}

#[test]
fn nvvm_grid_proven_term_reads_need_no_fault_inputs() {
    let source = grid_helper_source(false).replace("return t[[k]]", "return t[[0]]");
    let text = llvm_text(
        compile(
            &nvvm_session(),
            "grid-proven-term.fab",
            &source,
            ModuleCompileRequest::default(),
        ),
        "proven grid term",
    );
    let term = helper_text(&text, "_term(");
    assert!(!term.contains("fault.count"), "{term}");
    assert!(!term.contains("gr.fault.element"), "{term}");
    assert!(!text.contains("cmpxchg"), "no index fault record: {text}");
}

#[test]
fn grid_key_reads_without_a_checker_proof_are_still_refused() {
    let source = grid_helper_source(true).replace("per [keys[i]]", "per [keys[i + 1]]");
    let result = compile(
        &nvvm_session(),
        "grid-unproven-key.fab",
        &source,
        ModuleCompileRequest::default(),
    );
    assert!(!result.success(), "unproven source-level key read must remain refused");
}

/// These source programs failed with two/seven arguments against three/eight
/// lowered parameters. Their launch-supplied lane must not enter the invocation
/// frame, and neither tensor inputs nor mutable outputs may disappear.
#[test]
fn llvm_host_kernel_frames_keep_the_original_corpus_arguments() {
    for (case, count) in [
        ("concept/performance-fast-forms/performance.fab", 2),
        ("concept/performance-host-thread-kernel/performance-host-thread-kernel.fab", 2),
        ("kernel/f64-cpu/f64-cpu.fab", 7),
    ] {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../corpus/reference")
            .join(case);
        let source = std::fs::read_to_string(&path).expect("read kernel corpus case");
        let code = llvm_text(
            compile(
                &test_session(Target::MirLlvmHost),
                path.to_str().expect("UTF-8 corpus path"),
                &source,
                ModuleCompileRequest::default(),
            ),
            case,
        );
        let fields = vec!["ptr"; count].join(", ");
        assert!(
            code.contains(&format!("%faber.region.1.member.0.args = type {{ {fields} }}")),
            "{case}: exactly the original tensor bindings, no lane builtin:\n{code}"
        );
        assert_eq!(
            code.lines()
                .filter(|line| { line.contains("store ptr ") && line.contains(", ptr %faber.region.arg") })
                .count(),
            count,
            "{case}: every argument is stored in the frame"
        );
        assert!(
            code.lines().any(|line| {
                line.contains("call void @__faber_prepared_region_1(i64 ")
                    && line.contains(", i32 0, ptr %faber.region.args")
                    && line.ends_with(", ptr null)")
            }),
            "{case}: void kernels retain a member-specific invocation"
        );
    }
}
