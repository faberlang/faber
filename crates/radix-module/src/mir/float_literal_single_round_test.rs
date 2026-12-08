//! Issue #12501: end-to-end execution of lone float literals and `>= 2`-op
//! literal trees on both the MIR interpreter and the Cranelift JIT.

#[cfg(feature = "interpreter")]
#[test]
fn float_literal_single_round_mir_interpreter() {
    use crate::codegen::Target;
    use crate::driver::{Config, Session};
    use crate::mir::{BufferHost, run_source};

    const WITNESS_F32: &str = "1.00000017881393421514957253748434595763683319091796875";
    const WITNESS_F16: &str = "1.00146484374999988897769753748434595763683319091796875";
    const WITNESS_BF16: &str = "1.01171874999999988897769753748434595763683319091796875";
    const WITNESS_E4M3: &str = "1.18749999999999988897769753748434595763683319091796875";

    let source = format!(
        "+++\nlocale = \"en\"\n+++\n\
         const f32 C0 = {WITNESS_F32}\n\
         const f32 C2 = {WITNESS_F32} + 0.0 + 0.0\n\
         const f32 CN = -{WITNESS_F32}\n\
         fn id(f32 x) → f32 {{ return x }}\n\
         main {{\n\
             let f32 lone ← {WITNESS_F32}\n\
             let f32 oneop ← {WITNESS_F32} + 0.0\n\
             let f32 twoop ← {WITNESS_F32} + 0.0 + 0.0\n\
             let f32 neg ← -{WITNESS_F32}\n\
             let f32 nzero ← -0.0\n\
             print \"§,§,§\"(lone ↦ b32, oneop ↦ b32, twoop ↦ b32)\n\
             print \"§,§\"(neg ↦ b32, nzero ↦ b32)\n\
             let f16 h0 ← {WITNESS_F16}\n\
             let f16 h1 ← {WITNESS_F16} + 0.0\n\
             let f16 h2 ← {WITNESS_F16} + 0.0 + 0.0\n\
             print \"§,§,§\"(h0 ↦ b16, h1 ↦ b16, h2 ↦ b16)\n\
             let bf16 b0 ← {WITNESS_BF16}\n\
             let bf16 b1 ← {WITNESS_BF16} + 0.0\n\
             let bf16 b2 ← {WITNESS_BF16} + 0.0 + 0.0\n\
             print \"§,§,§\"(b0 ↦ b16, b1 ↦ b16, b2 ↦ b16)\n\
             let float[4, 3] p0 ← {WITNESS_E4M3}\n\
             let float[4, 3] p2 ← {WITNESS_E4M3} + 0.0 + 0.0\n\
             print \"§,§\"(p0 ↦ b8, p2 ↦ b8)\n\
             let trapping<f32> tr ← {WITNESS_F32} + 0.0 + 0.0\n\
             let saturating<f32> sa ← {WITNESS_F32}\n\
             print \"§,§,§,§,§,§\"(C0 ↦ b32, C2 ↦ b32, CN ↦ b32, id({WITNESS_F32} + 0.0 + 0.0) ↦ b32, (tr ↦ f32) ↦ b32, (sa ↦ f32) ↦ b32)\n\
         }}\n"
    );

    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("en locale pack");
    let session = Session::new(
        Config::default()
            .with_target(Target::MirStepper)
            .with_locale_pack(pack),
    );
    let mut host = BufferHost::default();
    run_source(&session, "float-literal-single-round.fab", &source, &mut host)
        .unwrap_or_else(|err| panic!("MIR interpreter failed: {err:?}"));
    assert_eq!(
        host.stdout_lines,
        vec![
            "0x3f800001,0x3f800001,0x3f800001",
            "0xbf800001,0x80000000",
            "0x3c01,0x3c01,0x3c01",
            "0x3f81,0x3f81,0x3f81",
            "0x39,0x39",
            "0x3f800001,0x3f800001,0xbf800001,0x3f800001,0x3f800001,0x3f800001",
        ]
    );
}

#[cfg(feature = "mir-clif")]
#[test]
fn float_literal_single_round_clif_jit() {
    use std::io::Write;
    use std::path::Path;
    use std::process::Command;

    use faber_cli::package::{self, DeviceChoice, HostRunRouting, KernelPolicy, mir::CpuDeviceShape};

    use crate::Target;
    use crate::driver::{SectionStream, normalize_section_text, split_frontmatter};

    const CHILD: &str = "FABER_FLOAT_SINGLE_ROUND_CHILD";
    const OUTPUT_START: &str = "-- program stdout --\n";
    let input = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/host-float-round-once/float-literal-single-round/main.fab");

    if std::env::var_os(CHILD).is_some() {
        package::register_clif_runtime();
        let kernel = KernelPolicy::default();
        let (config, pack) = package::config_with_locale(Target::MirClif, &input, None, None).unwrap();
        print!("{OUTPUT_START}");
        std::io::stdout().flush().unwrap();
        package::cmd_run_clif_jit(
            &input,
            None,
            None,
            kernel,
            Some((kernel.apply(config, Some(&input)), pack)),
            DeviceChoice::Cpu.selection(),
            CpuDeviceShape::default(),
            false,
            HostRunRouting::default(),
            &[],
            None,
            Default::default(),
        );
        panic!("CLIF JIT returned without executing {}", input.display());
    }

    let source = std::fs::read_to_string(&input).expect("read behavior case");
    let split = split_frontmatter(&source).expect("split frontmatter");
    let expected = split
        .sections
        .iter()
        .find(|section| section.stream == SectionStream::Stdout)
        .map(|section| normalize_section_text(section.content))
        .expect("case must carry stdout section");

    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "mir::float_literal_single_round_test::float_literal_single_round_clif_jit",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .expect("spawn child test");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "CLIF JIT failed: {stderr}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let actual = normalize_section_text(
        stdout
            .split_once(OUTPUT_START)
            .map(|(_, body)| body)
            .unwrap_or_else(|| panic!("missing output marker:\n{stdout}")),
    );
    assert_eq!(actual, expected, "CLIF JIT stdout mismatch");
}
