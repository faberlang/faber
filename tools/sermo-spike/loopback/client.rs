// Run Faber's generated async caller with a one-route TCP HostDispatch.
// The socket belongs to this process, never to an individual future.
include!("../target/tcp/request.rs");
include!("../target/tcp/read.rs");
use faber::frame::{Cancellation, DispatchError, HostDispatch, ResponseSender, SermoRequest};
use std::{
    cell::RefCell,
    future::Future,
    io::{BufReader, Read, Write},
    net::TcpListener,
    process::Command,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    task::{Context, Poll, Wake, Waker},
    time::{Duration, Instant},
};

struct Link(&'static str);
struct Ticket(i64, ResponseSender, Cancellation);
thread_local! {static NEW:RefCell<Option<Ticket>>=const {RefCell::new(None)};}
impl HostDispatch for Link {
    fn start(
        &self,
        req: SermoRequest,
        reply: ResponseSender,
        cancel: Cancellation,
    ) -> Result<(), DispatchError> {
        assert_eq!(req.route, self.0);
        let faber::Valor::Numerus(x) = req.opener else {
            panic!("unexpected opener")
        };
        assert!(NEW.replace(Some(Ticket(x, reply, cancel))).is_none());
        Ok(())
    }
}
struct Signal(AtomicUsize);
impl Wake for Signal {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}
fn input(id: u32) -> i64 {
    (id.wrapping_mul(2654435761).rotate_left(13) % 120) as i64
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let mode = &args[1];
    let n: u32 = args[2].parse().unwrap();
    let width: u32 = args[3].parse().unwrap();
    assert!(n > 0 && width > 0 && n % width == 0 && width <= 10_000_000);
    let resident = mode == "resident";
    let banks: u32 = if resident {
        args[5].parse().unwrap()
    } else {
        1
    };
    let rows: u32 = if resident {
        args[4].parse().unwrap()
    } else {
        0
    };
    if resident {
        assert!((2..=i32::MAX as u32).contains(&rows));
    }
    let tag = if resident { 2 } else { 1 };
    let key = |id: u32| -> i64 {
        match id {
            0 => 0,
            1 => i64::from(rows - 1),
            _ => i64::from(id.wrapping_mul(2654435761).rotate_left(13) % rows),
        }
    };
    let route = if resident {
        "@bench/remote:lookup"
    } else {
        "@bench/remote:transform"
    };
    faber::frame::install_host_dispatch(Arc::new(Link(route))).unwrap();
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let mut cmd = match mode.as_str() {
        "cpu" => Command::new("target/tcp/answer"),
        "metal" | "batch" | "scoped" | "resident" => {
            let mut c = Command::new("faber");
            let source = format!("target/table/rows-{rows}.fab");
            let suffix = if resident {
                format!("-{rows}-{banks}")
            } else {
                String::new()
            };
            c.args([
                "run",
                "--device",
                "metal",
                "--stats-file",
                &format!("target/tcp/{mode}-{n}-{width}{suffix}.json"),
                "--library-home",
                "../../native",
                if resident {
                    &source
                } else if mode == "scoped" {
                    "target/tcp/scoped.fab"
                } else if mode == "batch" {
                    "loopback/batch.fab"
                } else {
                    "loopback/metal.fab"
                },
                "--",
            ]);
            c
        }
        _ => panic!("unknown mode"),
    };
    let start = Instant::now();
    cmd.args([port.to_string(), n.to_string(), width.to_string()]);
    if resident {
        cmd.arg(banks.to_string());
    }
    let mut server = cmd.spawn().unwrap();
    eprintln!(
        "client={} server={} port={port}",
        std::process::id(),
        server.id()
    );
    listener.set_nonblocking(true).unwrap();
    let (socket, peer) = loop {
        match listener.accept() {
            Ok(s) => break s,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                if let Some(exit) = server.try_wait().unwrap() {
                    panic!("answer process exited {exit}")
                }
                if start.elapsed() > Duration::from_secs(10) {
                    let _ = server.kill();
                    let _ = server.wait();
                    panic!("connect timeout")
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            Err(e) => panic!("{e}"),
        }
    };
    assert!(peer.ip().is_loopback());
    drop(listener);
    socket.set_nonblocking(false).unwrap();
    socket.set_nodelay(true).unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(35)))
        .unwrap();
    socket
        .set_write_timeout(Some(Duration::from_secs(35)))
        .unwrap();
    let mut io = BufReader::new(socket);
    let connected = Instant::now();
    let mut complete = 0;
    let mut first_us = 0;
    let mut packets = Vec::with_capacity(width as usize * if resident { 9 } else { 6 });
    let mut tasks = Vec::with_capacity(width as usize);
    for base in (0..n).step_by(width as usize) {
        packets.clear();
        tasks.clear();
        for id in base..base + width {
            let arg = if resident { key(id) } else { input(id) };
            let mut f = Box::pin(async move {
                if resident {
                    lookup(arg).await
                } else {
                    request(arg).await
                }
            });
            let signal = Arc::new(Signal(AtomicUsize::new(0)));
            let w = Waker::from(signal.clone());
            assert!(f.as_mut().poll(&mut Context::from_waker(&w)).is_pending());
            let Ticket(x, sender, cancel) = NEW.take().expect("no dispatch");
            assert_eq!(x, arg);
            tasks.push(Some((f, signal, w, sender, cancel)));
            packets.push(tag);
            packets.extend_from_slice(&id.to_le_bytes());
            if resident {
                packets.extend_from_slice(&(x as u32).to_le_bytes());
            } else {
                packets.push(x as u8);
            }
        }
        io.get_mut().write_all(&packets).unwrap();
        for expected in (base..base + width).rev() {
            let mut frame = [0; 6];
            io.read_exact(&mut frame).unwrap();
            assert_eq!(frame[0], tag);
            let id = u32::from_le_bytes(frame[1..5].try_into().unwrap());
            assert_eq!(id, expected);
            let (mut f, signal, w, sender, cancel) = tasks[(id - base) as usize].take().unwrap();
            assert!(!cancel.is_cancelled());
            assert_eq!(signal.0.load(Ordering::Relaxed), 0);
            sender.item(faber::Valor::Numerus(frame[5].into())).unwrap();
            sender.done().unwrap();
            assert_eq!(signal.0.load(Ordering::Relaxed), 1);
            assert_eq!(
                f.as_mut().poll(&mut Context::from_waker(&w)),
                Poll::Ready(if resident {
                    (key(id) + i64::from((id / width) % banks)) % 251 + 1
                } else {
                    2 * input(id) + 7
                }),
                "reply for request {id}, opener {arg}",
                arg = if resident { key(id) } else { input(id) }
            );
            if complete == 0 {
                first_us = connected.elapsed().as_micros();
            }
            complete += 1;
        }
    }
    let elapsed = connected.elapsed();
    assert_eq!(complete, n);
    assert_eq!(io.read(&mut [0]).unwrap(), 0);
    assert!(server.wait().unwrap().success());
    println!(
        "mode={mode} rows={rows} banks={banks} n={n} window={width} checked={complete} connections=1 first_us={first_us} startup_us={} exchange_us={} total_us={}",
        (connected - start).as_micros(),
        elapsed.as_micros(),
        start.elapsed().as_micros()
    );
}
