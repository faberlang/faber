// One-shot control. The generated native caller invokes its normal Faber main.
use std::{
    io::{Read, Write},
    net::TcpListener,
    process::Command,
    time::{Duration, Instant},
};
pub(super) fn once(x: u8) -> u8 {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let mut command = match std::env::args().nth(1).as_deref() {
        Some("cpu") => Command::new("target/tcp/answer"),
        Some("metal") => {
            let mut c = Command::new("faber");
            c.args([
                "run",
                "--device",
                "metal",
                "--stats-file",
                "target/tcp/once.json",
                "--library-home",
                "../../native",
                "loopback/metal.fab",
                "--",
            ]);
            c
        }
        _ => panic!("expected cpu or metal"),
    };
    let mut peer = command
        .arg(port.to_string())
        .args(["1", "1"])
        .spawn()
        .unwrap();
    let start = Instant::now();
    listener.set_nonblocking(true).unwrap();
    let (mut socket, addr) = loop {
        match listener.accept() {
            Ok(pair) => break pair,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                if let Some(exit) = peer.try_wait().unwrap() {
                    panic!("answer exited {exit}")
                }
                if start.elapsed() > Duration::from_secs(8) {
                    let _ = peer.kill();
                    let _ = peer.wait();
                    panic!("connection timed out")
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            Err(e) => panic!("{e}"),
        }
    };
    drop(listener);
    assert!(addr.ip().is_loopback());
    socket.set_nonblocking(false).unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let bytes = [1, 1, 0, 0, 0, x];
    // Intentionally split the header to exercise the server read loop.
    socket.write_all(&bytes[..2]).unwrap();
    std::thread::sleep(Duration::from_millis(5));
    socket.write_all(&bytes[2..]).unwrap();
    let mut answer = [0; 6];
    socket.read_exact(&mut answer).unwrap();
    assert_eq!(&answer[..5], &bytes[..5]);
    assert!(peer.wait().unwrap().success());
    eprintln!(
        "native client={} server={} port={port} request={x} reply={}",
        std::process::id(),
        peer.id(),
        answer[5]
    );
    answer[5]
}
