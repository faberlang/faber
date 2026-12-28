// Resident package analysis -> validated MIR -> sealed LIR -> native bytes.
use faber_cli::package;
use faber_emitter_api::{EmitterRequest, InProcessEmitter};
use rayon::prelude::*;
use std::{
    io::Write,
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
    time::Instant,
};

static MIR: AtomicU64 = AtomicU64::new(0);
static LIR: AtomicU64 = AtomicU64::new(0);
static ISA: AtomicU64 = AtomicU64::new(0);

fn compile(path: &str) -> Result<(Vec<u8>, String), String> {
    let t = Instant::now();
    let p = std::fs::canonicalize(Path::new(path)).map_err(|e| format!("IO {e}"))?;
    let config =
        package::product_locale_base().with_target(radix::module::codegen::Target::MirClif);
    let config = package::KernelPolicy::default().apply(config, Some(&p));
    let mut diagnostics = String::new();
    let prog =
        package::with_native_lowered_package_mir_and_help(&config, &p, |unit, help, warnings| {
            if !warnings.is_empty() {
                let pack = package::load_locale_pack_for_input(&p, None).ok().flatten();
                for d in warnings {
                    diagnostics.push_str(
                        &pack
                            .as_ref()
                            .and_then(|pk| {
                                radix::module::diagnostics::render_plain_with_pack(d, pk).ok()
                            })
                            .unwrap_or_else(|| radix::module::diagnostics::render_plain(d)),
                    );
                    diagnostics.push('\n');
                }
            }
            MIR.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
            let l = Instant::now();
            let r = radix::services::lower_validated_mir_to_lir_program_with_options(
                &unit.validated,
                help,
                true,
            );
            LIR.fetch_add(l.elapsed().as_micros() as u64, Ordering::Relaxed);
            r
        })
        .map_err(|d| format!("MIR {}", radix::module::diagnostics::render_plain(&d[0])))?
        .map_err(|e| format!("LIR {}", e.join(" ")))?;
    let start = Instant::now();
    let text;
    let mut request = if std::env::var_os("SPIKE_DOCUMENT").is_some() {
        text = format!(
            "+++ sexp lir\n{}\n",
            radix_lir::sexp::encode(&prog).to_string_pretty()
        );
        EmitterRequest::emit_document(&text)
    } else {
        EmitterRequest::emit_sealed_ir(&prog)
    };
    // The standalone CLI explicitly selects none unless --release is set.
    request.options.opt = Some(if std::env::var_os("SPIKE_BASIC").is_some() {
        faber_emitter_api::OptMode::Basic
    } else {
        faber_emitter_api::OptMode::None
    });
    let r = faber_gen_isa::PLUGIN.execute(request);
    if let Some(prefix) = std::env::var_os("SPIKE_DUMP") {
        let base = std::path::PathBuf::from(prefix).join(path.replace('/', "_"));
        std::fs::write(
            base.with_extension("lir"),
            radix_lir::sexp::encode(&prog).to_string_pretty(),
        )
        .map_err(|e| format!("DUMP {e}"))?;
        if let Ok(obj) = &r {
            std::fs::write(base.with_extension("o"), &obj.bytes)
                .map_err(|e| format!("DUMP {e}"))?;
        }
    }
    ISA.fetch_add(start.elapsed().as_micros() as u64, Ordering::Relaxed);
    r.map(|p| (p.bytes, diagnostics))
        .map_err(|e| format!("ISA {}", String::from_utf8_lossy(&e.to_stderr_bytes())))
}

fn compile_safe(path: &str) -> Result<(Vec<u8>, String), String> {
    std::panic::catch_unwind(|| compile(path)).unwrap_or_else(|_| Err("compiler panic".into()))
}

fn main() {
    let t = Instant::now();
    let a: Vec<_> = std::env::args().collect();
    let jobs: usize = a[1].parse().unwrap();
    assert!(jobs > 0, "expected a positive compiler thread count");
    let list = std::fs::read_to_string(&a[2]).unwrap();
    let paths: Vec<_> = list.lines().filter(|l| !l.is_empty()).collect();
    assert_eq!(
        paths.iter().collect::<std::collections::HashSet<_>>().len(),
        paths.len()
    );
    assert!(faber_gen_isa::is_available());
    package::register_clif_runtime();
    // The current comptime evaluator forks and flushes stdout. Finish
    // those inputs before starting the pool or holding a stdout lock.
    let mut early = std::collections::HashMap::new();
    for &p in &paths {
        let src = std::fs::read_to_string(p).unwrap();
        if src.contains("comptime") || src.contains("praefixum") {
            early.insert(p, compile_safe(p));
        }
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(jobs)
        .stack_size(32 * 1024 * 1024)
        .build_global()
        .unwrap();
    let mut ok = 0;
    let mut out = std::io::stdout();
    for chunk in paths.chunks(512) {
        let results: Vec<_> = chunk
            .par_iter()
            .map(|p| {
                if let Some(result) = early.get(p) {
                    return result.clone();
                }
                compile_safe(p)
            })
            .collect();
        for (path, result) in chunk.iter().zip(results) {
            let (bytes, diagnostics) = match result {
                Ok(b) => {
                    ok += 1;
                    b
                }
                Err(e) => {
                    eprintln!(
                        "UNAVAILABLE {path}: {}",
                        e.lines().next().unwrap_or("unknown")
                    );
                    (vec![], String::new())
                }
            };
            out.write_all(&(bytes.len() as u64).to_le_bytes()).unwrap();
            out.write_all(&bytes).unwrap();
            if !bytes.is_empty() {
                out.write_all(&(diagnostics.len() as u64).to_le_bytes())
                    .unwrap();
                out.write_all(diagnostics.as_bytes()).unwrap();
            }
        }
        out.flush().unwrap();
    }
    eprintln!(
        "sources={} emitted={ok} threads={jobs} wall={:?} summed_us MIR={} LIR={} ISA={}",
        paths.len(),
        t.elapsed(),
        MIR.load(Ordering::Relaxed),
        LIR.load(Ordering::Relaxed),
        ISA.load(Ordering::Relaxed)
    );
}
