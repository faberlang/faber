//! `faber debug abi` command handler.

use std::io::Write;

use crate::cli::{AbiArgs, AbiFormat};

/// Render the compiler's ABI contract to stdout or an optional file.
pub fn cmd_abi(args: AbiArgs) {
    let payload = radix::abi::AbiPayload::current();
    let rendered = match args.format {
        AbiFormat::Json => radix::abi::render_json(&payload),
        AbiFormat::Rust => radix::abi::render_rust(&payload),
    };
    let text = rendered.unwrap_or_else(|error| {
        eprintln!("faber debug abi: failed to render ABI payload: {error}");
        faber_cli::exit_status::exit_software();
    });

    match args.output {
        None => {
            let stdout = std::io::stdout();
            if let Err(error) = writeln!(stdout.lock(), "{text}") {
                eprintln!("faber debug abi: failed to write to stdout: {error}");
                faber_cli::exit_status::exit_cant_create();
            }
        }
        Some(path) => {
            if let Err(error) = std::fs::write(&path, format!("{text}\n")) {
                eprintln!(
                    "faber debug abi: failed to write {}: {error}",
                    path.display()
                );
                faber_cli::exit_status::exit_cant_create();
            }
        }
    }
}
