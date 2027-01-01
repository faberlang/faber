//! Byte-transparent stdio-to-Unix-socket helper for authenticated SSH server subsystems.

#[cfg(unix)]
#[path = "faber_mesh_stdio/mod.rs"]
mod faber_mesh_stdio;

#[cfg(unix)]
fn main() {
    faber_channel_wire::sys::ignore_sigpipe();
    if let Err(err) = faber_mesh_stdio::run_cli(std::env::args_os()) {
        eprintln!("faber-mesh-stdio: {err}");
        std::process::exit(1);
    }
}

#[cfg(not(unix))]
fn main() {
    eprintln!("faber-mesh-stdio: unsupported on non-Unix platforms");
    std::process::exit(1);
}
