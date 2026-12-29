//! Minimal process-owning host with an explicit compiler subcommand.
use std::ffi::{OsStr, OsString};
use std::io::Write;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os();
    let _host_name = args.next();
    if args.next().as_deref() != Some(OsStr::new("compiler")) {
        eprintln!("usage: embedded-host compiler <faber arguments>");
        std::process::exit(64);
    }
    // Optional trace records each host entry, including compiler child processes.
    if let Some(path) = std::env::var_os("FABER_HOST_TRACE") {
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?;
        writeln!(file, "compiler")?;
    }
    faber_bundle::register();
    if faber_emitter_api::get("rust").is_none() {
        return Err("full bundle did not register its Rust emitter".into());
    }
    faber_cli::configure_cli_reentry(std::env::current_exe()?, vec![OsString::from("compiler")])
        .map_err(|_| "CLI reentry already configured")?;
    let cli_args = std::iter::once(OsString::from("faber")).chain(args);
    let accepted = faber_cli::run_cli_with_args_filtered(cli_args, |invocation| {
        !matches!(invocation, faber_cli::CliInvocation::Command("update"))
    });
    if !accepted {
        eprintln!("host refused command");
        std::process::exit(77);
    }
    Ok(())
}
