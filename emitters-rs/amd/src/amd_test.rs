//! Tests for build-time AMDGPU LLVM IR to HSACO compilation.
//!
//! Argument construction and `ld.lld` discovery are pure. The relocatable-object proof needs
//! only clang with the AMDGPU backend and skips when no LLVM toolchain is discoverable. The
//! full compile-and-link proof needs `ld.lld` too and is an ignored toolchain test.

use super::*;
use crate::test_support::test_temp_dir;
use std::ffi::OsStr;

/// An elementwise add over global-address-space buffers, one element per work-item.
const ADD_KERNEL_IR: &str = r#"target datalayout = "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1"
target triple = "amdgcn-amd-amdhsa"

declare i32 @llvm.amdgcn.workitem.id.x()

define amdgpu_kernel void @add_kernel(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %out) {
entry:
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %i = zext i32 %id to i64
  %pa = getelementptr float, ptr addrspace(1) %a, i64 %i
  %pb = getelementptr float, ptr addrspace(1) %b, i64 %i
  %po = getelementptr float, ptr addrspace(1) %out, i64 %i
  %x = load float, ptr addrspace(1) %pa, align 4
  %y = load float, ptr addrspace(1) %pb, align 4
  %s = fadd float %x, %y
  store float %s, ptr addrspace(1) %po, align 4
  ret void
}
"#;

const ET_REL: u16 = 1;
const ET_DYN: u16 = 3;
const EM_AMDGPU: u16 = 224;
const ELFOSABI_AMDGPU_HSA: u8 = 64;
/// `EF_AMDGPU_MACH_AMDGCN_GFX942` from LLVM's `ELF.h`.
const EF_AMDGPU_MACH_AMDGCN_GFX942: u32 = 0x04c;
const EF_AMDGPU_MACH_MASK: u32 = 0x0ff;

struct ElfHeader {
    class: u8,
    osabi: u8,
    e_type: u16,
    e_machine: u16,
    e_flags: u32,
}

fn parse_elf64_header(bytes: &[u8]) -> ElfHeader {
    assert!(bytes.len() >= 64, "too short for an ELF64 header");
    assert_eq!(&bytes[..4], b"\x7fELF", "ELF magic");
    assert_eq!(bytes[5], 1, "little-endian ELF");
    ElfHeader {
        class: bytes[4],
        osabi: bytes[7],
        e_type: u16::from_le_bytes([bytes[16], bytes[17]]),
        e_machine: u16::from_le_bytes([bytes[18], bytes[19]]),
        e_flags: u32::from_le_bytes([bytes[48], bytes[49], bytes[50], bytes[51]]),
    }
}

fn toolchain_clang() -> Option<PathBuf> {
    LlvmHostToolchain::discover()
        .ok()
        .map(|toolchain| toolchain.clang)
}

fn strings(args: &[OsString]) -> Vec<&str> {
    args.iter()
        .map(|arg| arg.to_str().expect("utf-8 arg"))
        .collect()
}

#[test]
fn compile_args_select_amdhsa_target_and_read_ir_from_stdin() {
    let args = amdgpu_compile_args("gfx942", Path::new("/tmp/k.o"));
    let args = strings(&args);
    assert!(args.contains(&"--target=amdgcn-amd-amdhsa"));
    assert!(args.contains(&"-mcpu=gfx942"));
    assert!(args.contains(&"-mcode-object-version=5"));
    assert!(args.contains(&"-nogpulib"));
    assert!(args.contains(&"-c"));
    let output = args.iter().position(|arg| *arg == "-o").expect("-o");
    assert_eq!(args[output + 1], "/tmp/k.o");
    assert_eq!(args.last(), Some(&"-"), "IR is read from stdin");
}

#[test]
fn compile_args_pass_target_verbatim_and_leave_xnack_sramecc_unspecified() {
    let args = amdgpu_compile_args("gfx90a", Path::new("k.o"));
    let args = strings(&args);
    assert!(args.contains(&"-mcpu=gfx90a"));
    assert!(
        !args
            .iter()
            .any(|arg| arg.contains("xnack") || arg.contains("sramecc")),
        "xnack/sramecc stay in the `any` mode: {args:?}"
    );
}

#[test]
fn link_args_build_a_shared_object_from_the_given_paths() {
    let args = amdgpu_link_args(Path::new("/t/k.o"), Path::new("/t/k.hsaco"));
    let args = strings(&args);
    assert!(args.contains(&"-shared"));
    assert!(args.contains(&"/t/k.o"));
    let output = args.iter().position(|arg| *arg == "-o").expect("-o");
    assert_eq!(args[output + 1], "/t/k.hsaco");
}

#[test]
fn lld_is_found_beside_clang_before_path() {
    let beside = test_temp_dir("amd-lld-beside");
    let on_path = test_temp_dir("amd-lld-path");
    fs::write(beside.join("ld.lld"), b"").expect("write beside");
    fs::write(on_path.join("ld.lld"), b"").expect("write path");
    let search = std::env::join_paths([on_path.path()]).expect("join");
    let found = discover_lld(&beside.join("clang"), Some(&search)).expect("found");
    assert_eq!(found, beside.join("ld.lld"));
}

#[test]
fn lld_falls_back_to_path_when_not_beside_clang() {
    let beside = test_temp_dir("amd-lld-nobeside");
    let on_path = test_temp_dir("amd-lld-onpath");
    fs::write(on_path.join("ld.lld"), b"").expect("write path");
    let search = std::env::join_paths([on_path.path()]).expect("join");
    let found = discover_lld(&beside.join("clang"), Some(&search)).expect("found");
    assert_eq!(found, on_path.join("ld.lld"));
}

#[test]
fn bare_clang_name_still_searches_path_for_lld() {
    let on_path = test_temp_dir("amd-lld-bare");
    fs::write(on_path.join("ld.lld"), b"").expect("write path");
    let search = std::env::join_paths([on_path.path()]).expect("join");
    let found = discover_lld(Path::new("clang"), Some(&search)).expect("found");
    assert_eq!(found, on_path.join("ld.lld"));
}

#[test]
fn missing_lld_names_the_tool_and_the_lld_linker() {
    let beside = test_temp_dir("amd-lld-missing");
    let empty_path: Option<&OsStr> = None;
    let error = discover_lld(&beside.join("clang"), empty_path).expect_err("no lld");
    assert!(error.contains("ld.lld"), "{error}");
    assert!(error.contains("LLVM `lld` linker"), "{error}");
}

#[test]
fn clang_compiles_amdgpu_ir_to_a_gfx942_relocatable_object() {
    let Some(clang) = toolchain_clang() else {
        eprintln!("amdgpu object test skipped: LLVM toolchain not available");
        return;
    };
    let dir = test_temp_dir("amd-object");
    let object = dir.join("k.o");
    compile_amdgpu_to_object(&clang, ADD_KERNEL_IR, "gfx942", &object, &[])
        .expect("clang -c must produce an AMDGPU object");
    let header = parse_elf64_header(&fs::read(&object).expect("read object"));
    assert_eq!(header.class, 2, "ELF64");
    assert_eq!(header.e_type, ET_REL);
    assert_eq!(header.e_machine, EM_AMDGPU);
    assert_eq!(header.osabi, ELFOSABI_AMDGPU_HSA);
    assert_eq!(
        header.e_flags & EF_AMDGPU_MACH_MASK,
        EF_AMDGPU_MACH_AMDGCN_GFX942,
        "flags {:#x}",
        header.e_flags
    );
}

#[test]
fn object_compilation_reports_invalid_ir_with_clang_stderr() {
    let Some(clang) = toolchain_clang() else {
        eprintln!("amdgpu object test skipped: LLVM toolchain not available");
        return;
    };
    let dir = test_temp_dir("amd-object-bad");
    let error = compile_amdgpu_to_object(&clang, "this is not IR", "gfx942", &dir.join("k.o"), &[])
        .expect_err("invalid IR must fail");
    assert!(
        error.starts_with("AMDGPU object compilation failed"),
        "{error}"
    );
}

#[test]
fn object_compilation_reports_a_missing_compiler() {
    let dir = test_temp_dir("amd-object-nocc");
    let error = compile_amdgpu_to_object(
        &dir.join("no-such-clang"),
        ADD_KERNEL_IR,
        "gfx942",
        &dir.join("k.o"),
        &[],
    )
    .expect_err("missing compiler must fail");
    assert!(
        error.starts_with("spawn AMDGPU object compilation"),
        "{error}"
    );
}

#[test]
#[ignore = "toolchain test: spawns clang and ld.lld (LLVM lld); run with scripta/toolchain-tests"]
fn amdgpu_ir_compiles_and_links_to_a_loadable_hsaco_with_kernel_descriptor() {
    let hsaco = compile_amdgpu_to_code_object(ADD_KERNEL_IR, "gfx942", None)
        .expect("clang + ld.lld must produce a code object");
    let header = parse_elf64_header(&hsaco);
    assert_eq!(header.class, 2, "ELF64");
    assert_eq!(header.e_type, ET_DYN, "HSACO is a shared object");
    assert_eq!(header.e_machine, EM_AMDGPU);
    assert_eq!(header.osabi, ELFOSABI_AMDGPU_HSA);
    assert_eq!(
        header.e_flags & EF_AMDGPU_MACH_MASK,
        EF_AMDGPU_MACH_AMDGCN_GFX942
    );

    // The runtime resolves kernels through the exported `<kernel>.kd` descriptor symbol.
    let dir = test_temp_dir("amd-hsaco");
    let path = dir.join("add.hsaco");
    fs::write(&path, &hsaco).expect("write hsaco");
    let clang = toolchain_clang().expect("toolchain");
    let readelf = clang.with_file_name("llvm-readelf");
    let output = Command::new(&readelf)
        .arg("--symbols")
        .arg(&path)
        .output()
        .expect("run llvm-readelf");
    assert!(output.status.success(), "llvm-readelf failed");
    let symbols = String::from_utf8_lossy(&output.stdout);
    assert!(symbols.contains("add_kernel.kd"), "symbols:\n{symbols}");
}

#[test]
#[ignore = "toolchain test: spawns clang and ld.lld (LLVM lld); run with scripta/toolchain-tests"]
fn compile_to_code_object_removes_its_temp_directory() {
    let prefix = format!(".faber-amdgpu.tmp-{}-", std::process::id());
    let leftovers = || {
        fs::read_dir(std::env::temp_dir())
            .expect("read temp dir")
            .filter_map(Result::ok)
            .filter(|entry| entry.file_name().to_string_lossy().starts_with(&prefix))
            .count()
    };
    let before = leftovers();
    compile_amdgpu_to_code_object(ADD_KERNEL_IR, "gfx942", None).expect("compile");
    compile_amdgpu_to_code_object("not IR", "gfx942", None).expect_err("must fail");
    assert_eq!(leftovers(), before, "no temp directory may remain");
}

// --- ROCm device libraries -------------------------------------------------------------

/// IR that calls an `ocml` routine, as the lane-math helpers do.
const OCML_KERNEL_IR: &str = r#"target datalayout = "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1"
target triple = "amdgcn-amd-amdhsa"

declare float @__ocml_exp_f32(float)

define amdgpu_kernel void @exp_kernel(ptr addrspace(1) %a, ptr addrspace(1) %out) {
entry:
  %x = load float, ptr addrspace(1) %a, align 4
  %y = call float @__ocml_exp_f32(float %x)
  store float %y, ptr addrspace(1) %out, align 4
  ret void
}
"#;

/// Every bitcode file name a gfx942 compile links.
fn gfx942_library_names() -> Vec<String> {
    amd_device_library_names("gfx942").expect("gfx942 names")
}

/// A directory holding an empty placeholder for every gfx942 library, for lookup tests that
/// never hand the files to a compiler.
fn placeholder_libs(label: &str) -> crate::test_support::TestDir {
    let dir = test_temp_dir(label);
    for name in gfx942_library_names() {
        fs::write(dir.join(&name), b"").expect("write placeholder");
    }
    dir
}

#[test]
fn ir_without_ocml_or_ockl_needs_no_device_libraries() {
    // Even an explicit, nonexistent directory is not consulted.
    let libs = resolve_amd_device_libs(
        ADD_KERNEL_IR,
        "gfx942",
        Some(OsString::from("/no/such/dir")),
        None,
    )
    .expect("no libraries needed");
    assert_eq!(libs, Vec::<PathBuf>::new());
    assert!(!amd_needs_device_libs(ADD_KERNEL_IR));
    assert!(amd_needs_device_libs(OCML_KERNEL_IR));
    assert!(amd_needs_device_libs(
        "declare i32 @__ockl_get_local_size(i32)"
    ));
}

#[test]
fn the_libraries_are_math_then_the_strict_ieee_controls_for_the_target() {
    let names = gfx942_library_names();
    assert_eq!(&names[..2], ["ocml.bc", "ockl.bc"]);
    for control in [
        "oclc_daz_opt_off.bc",
        "oclc_unsafe_math_off.bc",
        "oclc_finite_only_off.bc",
        "oclc_correctly_rounded_sqrt_on.bc",
        "oclc_wavefrontsize64_on.bc",
        "oclc_isa_version_942.bc",
        "oclc_abi_version_500.bc",
    ] {
        assert!(
            names.iter().any(|name| name == control),
            "{control} in {names:?}"
        );
    }
    // Fast and flush-to-zero variants belong to the relaxed and unsafe tiers.
    assert!(
        !names
            .iter()
            .any(|name| name.contains("fast") || name.contains("daz_opt_on"))
    );
    let rdna = amd_device_library_names("gfx1100").expect("gfx1100 names");
    assert!(
        rdna.iter()
            .any(|name| name == "oclc_wavefrontsize64_off.bc"),
        "{rdna:?}"
    );
    assert!(
        rdna.iter().any(|name| name == "oclc_isa_version_1100.bc"),
        "{rdna:?}"
    );
    assert!(amd_device_library_names("sm_80").is_err());
}

#[test]
fn explicit_directory_wins_over_rocm_path_and_the_default() {
    let explicit = placeholder_libs("amd-libs-explicit");
    let rocm = test_temp_dir("amd-libs-rocm");
    fs::create_dir_all(rocm.join("amdgcn/bitcode")).expect("mkdir");
    let libs = resolve_amd_device_libs(
        OCML_KERNEL_IR,
        "gfx942",
        Some(explicit.path().as_os_str().to_owned()),
        Some(rocm.path().as_os_str().to_owned()),
    )
    .expect("explicit directory is complete");
    assert_eq!(libs.len(), gfx942_library_names().len());
    assert!(
        libs.iter().all(|lib| lib.starts_with(explicit.path())),
        "{libs:?}"
    );
    assert_eq!(libs[0], explicit.join("ocml.bc"));
}

#[test]
fn rocm_path_selects_amdgcn_bitcode_beneath_it() {
    let rocm = test_temp_dir("amd-libs-rocm-root");
    let bitcode = rocm.join("amdgcn/bitcode");
    fs::create_dir_all(&bitcode).expect("mkdir");
    for name in gfx942_library_names() {
        fs::write(bitcode.join(&name), b"").expect("write placeholder");
    }
    let libs = resolve_amd_device_libs(
        OCML_KERNEL_IR,
        "gfx942",
        None,
        Some(rocm.path().as_os_str().to_owned()),
    )
    .expect("ROCM_PATH install is complete");
    assert_eq!(libs[0], bitcode.join("ocml.bc"));
}

#[test]
fn a_configured_but_incomplete_source_is_terminal_and_names_what_it_tried() {
    // Explicit directory present but missing files; ROCM_PATH would be complete and must not
    // be used.
    let explicit = test_temp_dir("amd-libs-incomplete");
    fs::write(explicit.join("ocml.bc"), b"").expect("write");
    let rocm = test_temp_dir("amd-libs-complete-rocm");
    let bitcode = rocm.join("amdgcn/bitcode");
    fs::create_dir_all(&bitcode).expect("mkdir");
    for name in gfx942_library_names() {
        fs::write(bitcode.join(&name), b"").expect("write placeholder");
    }
    let error = resolve_amd_device_libs(
        OCML_KERNEL_IR,
        "gfx942",
        Some(explicit.path().as_os_str().to_owned()),
        Some(rocm.path().as_os_str().to_owned()),
    )
    .expect_err("incomplete explicit directory");
    assert!(error.contains("device.amd_device_libs"), "{error}");
    assert!(
        error.contains(&explicit.path().display().to_string()),
        "{error}"
    );
    assert!(error.contains("ockl.bc"), "{error}");
    assert!(
        !error.contains("missing ocml.bc"),
        "ocml.bc is present: {error}"
    );
    assert!(error.contains("ROCM_PATH"), "{error}");
    assert!(error.contains("/opt/rocm"), "{error}");
}

#[test]
fn rocm_path_failure_names_rocm_path_and_the_default_failure_names_the_standard_install() {
    let rocm = test_temp_dir("amd-libs-empty-rocm");
    let error = resolve_amd_device_libs(
        OCML_KERNEL_IR,
        "gfx942",
        None,
        Some(rocm.path().as_os_str().to_owned()),
    )
    .expect_err("empty ROCM_PATH");
    assert!(error.contains("ROCM_PATH resolved to directory"), "{error}");
    assert!(error.contains("amdgcn/bitcode"), "{error}");

    let error = resolve_amd_device_libs(OCML_KERNEL_IR, "gfx942", None, None);
    // Hosts that really have ROCm installed resolve; every other host names the default.
    if let Err(error) = error {
        assert!(error.contains("the standard ROCm installation"), "{error}");
        assert!(error.contains("/opt/rocm/amdgcn/bitcode"), "{error}");
    }
}

#[test]
fn device_library_args_link_each_file_as_builtin_bitcode() {
    let args = device_library_args(&[PathBuf::from("/l/ocml.bc"), PathBuf::from("/l/ockl.bc")]);
    assert_eq!(
        strings(&args),
        [
            "-Xclang",
            "-mlink-builtin-bitcode",
            "-Xclang",
            "/l/ocml.bc",
            "-Xclang",
            "-mlink-builtin-bitcode",
            "-Xclang",
            "/l/ockl.bc"
        ]
    );
    assert_eq!(device_library_args(&[]), Vec::<OsString>::new());
}

#[test]
fn compile_to_code_object_fails_before_any_tool_when_libraries_are_missing() {
    let empty = test_temp_dir("amd-libs-none");
    let error = compile_amdgpu_to_code_object(OCML_KERNEL_IR, "gfx942", Some(empty.path()))
        .expect_err("no libraries");
    assert!(error.contains("device.amd_device_libs"), "{error}");
}

/// Assemble LLVM IR text into a bitcode file with `llvm-as`.
fn assemble_bitcode(clang: &Path, ir: &str, output: &Path) {
    let assembler = clang.with_file_name("llvm-as");
    let source = output.with_extension("ll");
    fs::write(&source, ir).expect("write ir");
    let status = Command::new(&assembler)
        .arg(&source)
        .arg("-o")
        .arg(output)
        .status()
        .expect("run llvm-as");
    assert!(status.success(), "llvm-as failed for {}", output.display());
}

#[test]
#[ignore = "toolchain test: spawns clang, llvm-as and ld.lld (LLVM lld); run with scripta/toolchain-tests"]
fn stub_device_libraries_are_linked_so_ocml_calls_resolve_in_the_code_object() {
    // Real ROCm libraries are not required to prove the mechanism: stub bitcode defines the
    // symbols the kernel calls and the control constants. Without the link, `--no-undefined`
    // fails the code object link on the unresolved `__ocml_exp_f32`.
    let clang = toolchain_clang().expect("toolchain");
    let dir = test_temp_dir("amd-stub-libs");
    let triple = "target triple = \"amdgcn-amd-amdhsa\"\n";
    assemble_bitcode(
        &clang,
        &format!("{triple}define float @__ocml_exp_f32(float %x) {{\n  ret float %x\n}}\n"),
        &dir.join("ocml.bc"),
    );
    for name in gfx942_library_names() {
        if name != "ocml.bc" {
            let constant = name
                .trim_end_matches(".bc")
                .replace("oclc_", "__stub_oclc_");
            assemble_bitcode(
                &clang,
                &format!("{triple}@{constant} = addrspace(4) constant i32 1\n"),
                &dir.join(&name),
            );
        }
    }
    let unresolved =
        compile_amdgpu_to_code_object(OCML_KERNEL_IR, "gfx942", Some(&dir.join("none")))
            .expect_err("a missing directory fails closed");
    assert!(
        unresolved.contains("device.amd_device_libs"),
        "{unresolved}"
    );

    let hsaco = compile_amdgpu_to_code_object(OCML_KERNEL_IR, "gfx942", Some(dir.path()))
        .expect("kernel linked against stub libraries");
    let header = parse_elf64_header(&hsaco);
    assert_eq!(header.e_machine, EM_AMDGPU);
}
