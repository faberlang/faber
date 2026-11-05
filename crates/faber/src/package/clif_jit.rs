//! Cranelift JIT compilation and process-owning execution for `faber run`.
//!
//! Package-shaped inputs use `package_compile_result`; other files use the module
//! compiler. Both select the MIR Cranelift target with `ClifEngine::Jit`, so the
//! compiler still owns analyzed-HIR lowering, MIR validation, capability refusal,
//! and code generation. This module supplies the explicit runtime-symbol table
//! from the runtime already linked into Faber. It does not write object output,
//! invoke a system linker, or build a runtime archive.
//!
//! Compilation first returns an image or an unprinted failure. The explicit JIT
//! command reports failures and never falls back. The command layer may also try
//! the default engine for eligible runs: any compile/configuration failure then
//! declines silently for interpretation. Once an image starts, no fallback is
//! possible; retrying would duplicate program output and effects.
//!
//! Accepted images keep their executable code alive across the runtime call.
//! The runtime installs arguments and a root arena, then flushes output and returns
//! a status, or exits on a trap/uncaught failure. This module exits on normal
//! return as well, so successful execution never returns to its caller. These
//! entry points own process termination, not an isolated/reentrant execution
//! session for an embedding application. Reader and diagnostic locale selection
//! remain separate configuration inputs. `commands::run` owns engine eligibility
//! and interpreter fallback; this module only distinguishes compile decline from
//! the irreversible handoff to an accepted image.

use std::convert::Infallible;
use std::path::{Path, PathBuf};

use radix::module::codegen::Target;
use radix::module::{ClifEngine, ClifRuntimeTable, CompileResult, Diagnostic, Output};

use super::cmd::{package_compile_result, use_package_compiler};

/// A JIT compile result before this module prints diagnostics or starts execution.
/// The image variant, not target identity alone, authorizes process handoff.
enum JitCompile {
    /// The compiler returned a runnable image. The explicit target reports its
    /// diagnostics; the default engine intentionally discards them.
    Accepted {
        /// Compiler diagnostics retained for the explicit command; may be empty.
        diagnostics: Vec<Diagnostic>,
        /// Executable code and entry pointer, kept alive until execution ends.
        image: radix::module::ClifJitOutput,
        /// Diagnostic rendering pack, or `None` when configuration supplies none.
        locale_pack: Option<radix::module::locale::LocalePack>,
    },
    /// The compile declined the program (a named capability refusal, or any
    /// other compile-time failure); its diagnostics are carried, not printed.
    Declined {
        /// Unprinted compiler diagnostics; may be empty for an unexpected output.
        diagnostics: Vec<Diagnostic>,
        /// Pack selected during configuration for any eventual diagnostic rendering.
        locale_pack: Option<radix::module::locale::LocalePack>,
    },
    /// Configuration failed before compilation (for example an unknown locale).
    /// No rendering pack is carried because configuration did not return one.
    ConfigFailed(Box<Diagnostic>),
}

/// Compile `input` through the JIT route without printing or executing program code.
///
/// Package routing uses the same target-aware predicate as object compilation;
/// package inputs are made absolute before configuration and package compilation.
/// Both routes receive `device_mode` and the symbols of the runtime linked into
/// Faber. Only `Output::ClifJit` is accepted: absent or unexpected output declines,
/// even if the diagnostic vector is empty. Configuration failure is kept separate
/// because no diagnostic locale pack was returned. The caller owns reporting and
/// fallback policy; this function does not invoke an interpreter on failure.
fn compile_jit(
    input: &Path,
    locale: Option<&str>,
    diagnostics_locale: Option<&str>,
    device_mode: radix::module::driver::DeviceMode,
) -> JitCompile {
    let target = Target::MirClif;
    let is_package = use_package_compiler(target, input, false);
    let input_path: PathBuf = if is_package {
        crate::package::absolutize_path(input)
    } else {
        input.to_path_buf()
    };
    let (config, locale_pack) =
        match crate::package::config_with_locale(target, &input_path, locale, diagnostics_locale) {
            Ok(pair) => pair,
            Err(diagnostic) => return JitCompile::ConfigFailed(diagnostic),
        };
    let config = config
        .with_device_mode(device_mode)
        .with_clif_engine(ClifEngine::Jit(ClifRuntimeTable::new(
            faber_rt_clif::runtime_symbols(),
        )));
    let result: CompileResult = if is_package {
        package_compile_result(&config, &input_path, target)
    } else {
        radix::module::Compiler::new(config).compile(&input_path)
    };
    match result.output {
        Some(Output::ClifJit(image)) => JitCompile::Accepted {
            diagnostics: result.diagnostics,
            image,
            locale_pack,
        },
        _ => JitCompile::Declined {
            diagnostics: result.diagnostics,
            locale_pack,
        },
    }
}

/// `faber run --target clif-jit`: compile `input` in memory, run it with
/// `program_args` and exit with the program's own status.
///
/// A compile failure, including a shape the CLIF subset declines, prints the
/// diagnostics and exits exactly as `faber build --target clif` does. The
/// explicit target never falls back. Configuration failures also report and exit.
/// `locale` overrides source-reader selection, `diagnostics_locale` selects message
/// rendering, and `None` leaves each to product configuration policy. Relative
/// `input` paths are accepted; package routing normalizes them before compilation.
/// `device_mode` is forwarded to compiler configuration, not proof that the JIT
/// supports every requested device operation; unsupported shapes still decline.
/// `analysis` is the caller's interpreter-shaped configuration for the kernel-package
/// device route, or `None` when that configuration failed (the generic compile then
/// reports the failure); builds without the device runtime ignore it.
///
/// Compilation reads source/package/locale inputs. On acceptance, warnings are
/// rendered with `diagnostic_mode` before program execution. `program_args` are
/// copied into runtime argument state; this function adds no argument of its own.
/// Program I/O and other accepted runtime effects happen in this process.
/// Ordinary return uses the program status; runtime traps may terminate directly.
/// Termination does not unwind the caller's stack.
pub fn cmd_run_clif_jit(
    input: &Path,
    locale: Option<&str>,
    diagnostics_locale: Option<&str>,
    device_mode: radix::module::driver::DeviceMode,
    analysis: Option<(
        radix::module::driver::Config,
        Option<radix::module::locale::LocalePack>,
    )>,
    program_args: &[String],
    diagnostic_mode: radix::services::DiagnosticMode,
) -> ! {
    // Kernel packages take the device-session bridge route: the host half
    // JIT-compiles against the bridge symbols and kernels dispatch through the
    // same CPU session the interpreted device route drives. Preparation runs
    // exactly like the interpreter's device route (arguments bound, script
    // inputs resolved to their package), and only a unit that actually declares
    // a compute-stage function claims the route; anything else falls through
    // to the generic kernel-free JIT compile unchanged. Claimed failures are
    // final on this explicit target.
    let _ = &analysis;
    #[cfg(all(feature = "mir-clif", feature = "runner", feature = "device-runtime"))]
    super::clif_device::run_if_kernel_package(analysis, input, program_args, diagnostic_mode);
    match compile_jit(input, locale, diagnostics_locale, device_mode) {
        JitCompile::ConfigFailed(diagnostic) => crate::package::build_recipe::report_and_exit_mode(
            std::slice::from_ref(&*diagnostic),
            None,
            diagnostic_mode,
        ),
        JitCompile::Declined {
            diagnostics,
            locale_pack,
        } => {
            crate::postprocess::print_diagnostics(
                &diagnostics,
                diagnostic_mode,
                locale_pack.as_ref(),
            );
            eprintln!("compilation failed");
            crate::exit_status::exit_for_compile_failure(&diagnostics);
        }
        JitCompile::Accepted {
            diagnostics,
            image,
            locale_pack,
        } => {
            crate::postprocess::print_diagnostics(
                &diagnostics,
                diagnostic_mode,
                locale_pack.as_ref(),
            );
            run_image(&image, program_args);
        }
    }
}

/// The clif-jit half of `faber run` without `--target`.
///
/// Compiles through the same route as [`cmd_run_clif_jit`] and, when the
/// compiler returns a JIT image, runs it exactly as the explicit target does.
/// `None` means the lane declined at compile time — nothing has been printed
/// and no program code has run — and the caller must then interpret the input
/// exactly as the ordinary MIR-runner fallback does. The fallback is decided only from that
/// compile-time result: a program that accepted and then trapped or exited
/// nonzero on the JIT owns its process inside `run_image` and is never
/// re-run, so there is no double output and no second side effect.
///
/// `note` (the run `--debug` switch) names the engine on stderr on acceptance;
/// the note never writes stdout. The caller decides whether this route is eligible;
/// this function does not inspect other run options. Locale overrides have the
/// same meanings as for `cmd_run_clif_jit`.
///
/// Configuration failures also produce `None`. An accepted image discards compile
/// diagnostics, including warnings, before execution. `Some(Infallible)` is never
/// constructed: the only returning path is `None`; acceptance exits the process.
/// Declining can still read/analyze/compile inputs, but never executes program code.
pub fn run_default_engine_or_decline(
    input: &Path,
    locale: Option<&str>,
    diagnostics_locale: Option<&str>,
    device_mode: radix::module::driver::DeviceMode,
    program_args: &[String],
    note: bool,
) -> Option<Infallible> {
    let JitCompile::Accepted { image, .. } =
        compile_jit(input, locale, diagnostics_locale, device_mode)
    else {
        return None;
    };
    if note {
        eprintln!("debug: engine: clif-jit (default)");
    }
    // Keep compile warnings on the explicit target's reporting surface. The
    // default route must not add engine-dependent diagnostics to program stderr.
    run_image(&image, program_args);
}

/// Hand the process to the JIT image and exit with the program's own status.
///
/// The runtime returns on normal completion after arena cleanup and stdout
/// flushing; this function then exits explicitly. Runtime traps and uncaught
/// failures can exit before that return. No Rust panic is required for either path.
pub(super) fn run_image(image: &radix::module::ClifJitOutput, program_args: &[String]) -> ! {
    // SAFETY: `incipit` is this program's own `faber_clif_incipit`, a
    // C-ABI `(arena pointer) -> i32` function. `run_program` supplies a live
    // root arena and initializes process-wide runtime state. The borrowed image
    // keeps the entry callable for the whole call, and its registered runtime
    // symbols point into the runtime linked into this process. Both stay alive
    // whether execution returns a status or terminates the process directly.
    let status =
        unsafe { faber_rt_clif::run_program(program_args.to_vec(), image.program.incipit()) };
    std::process::exit(status);
}
