//! Minimal loopback TCP host for the transport-neutral relay.
//!
//! Run with `cargo run -p faber-channel-wire --example relay_host`.
use faber_channel_wire::relay::{Action, ConnectionId, Relay, RelayError};
use std::collections::{HashMap, VecDeque};
use std::io::{self, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::thread;
use std::time::Duration;

struct Peer {
    socket: TcpStream,
    output: VecDeque<u8>,
    close_after_flush: bool,
}

fn main() -> io::Result<()> {
    let listener = TcpListener::bind("127.0.0.1:7000")?;
    listener.set_nonblocking(true)?;
    let mut snapshot = Relay::new(u16::MAX, 1).checkpoint().map_err(other)?;
    let mut peers: HashMap<ConnectionId, Peer> = HashMap::new();
    let mut next_slot = 1;
    let mut buffer = vec![0; 65536];
    println!("relay listening on {}", listener.local_addr()?);
    loop {
        match listener.accept() {
            Ok((socket, _)) => {
                socket.set_nonblocking(true)?;
                let id = ConnectionId {
                    slot: next_slot,
                    generation: 1,
                };
                next_slot += 1;
                let mut relay = Relay::restore(&snapshot).map_err(other)?;
                relay.connect(id, None).map_err(other)?;
                peers.insert(
                    id,
                    Peer {
                        socket,
                        output: VecDeque::new(),
                        close_after_flush: false,
                    },
                );
                collect(relay.take_actions(), &mut peers);
                snapshot = relay.checkpoint().map_err(other)?;
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
            Err(e) => return Err(e),
        }
        let ids: Vec<_> = peers.keys().copied().collect();
        for id in ids {
            if peers.get(&id).is_some_and(|peer| peer.close_after_flush) {
                continue;
            }
            let event = match peers.get_mut(&id) {
                Some(peer) => match peer.socket.read(&mut buffer) {
                    Ok(0) => Some(None),
                    Ok(n) => Some(Some(n)),
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => None,
                    Err(_) => Some(None),
                },
                None => None,
            };
            if let Some(event) = event {
                let mut relay = Relay::restore(&snapshot).map_err(other)?;
                if let Some(n) = event {
                    match relay.input(id, &buffer[..n]) {
                        Ok(()) | Err(RelayError::Protocol(_)) => {}
                        Err(error) => return Err(other(error)),
                    }
                } else {
                    relay.close(id).map_err(other)?;
                    peers.remove(&id);
                }
                collect(relay.take_actions(), &mut peers);
                snapshot = relay.checkpoint().map_err(other)?;
            }
        }
        let mut failed = Vec::new();
        for (&id, peer) in &mut peers {
            while !peer.output.is_empty() {
                let (first, _) = peer.output.as_slices();
                match peer.socket.write(first) {
                    Ok(0) => {
                        failed.push(id);
                        break;
                    }
                    Ok(n) => {
                        peer.output.drain(..n);
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                    Err(_) => {
                        failed.push(id);
                        break;
                    }
                }
            }
        }
        for id in failed {
            if let Some(peer) = peers.remove(&id)
                && !peer.close_after_flush
            {
                let mut relay = Relay::restore(&snapshot).map_err(other)?;
                relay.close(id).map_err(other)?;
                collect(relay.take_actions(), &mut peers);
                snapshot = relay.checkpoint().map_err(other)?;
            }
        }
        peers.retain(|_, peer| {
            if peer.close_after_flush && peer.output.is_empty() {
                let _ = peer.socket.shutdown(Shutdown::Both);
                false
            } else {
                true
            }
        });
        thread::sleep(Duration::from_millis(1));
    }
}

fn collect(actions: Vec<Action>, peers: &mut HashMap<ConnectionId, Peer>) {
    for action in actions {
        match action {
            Action::Send { connection, bytes } => {
                if let Some(peer) = peers.get_mut(&connection) {
                    peer.output.extend(bytes);
                }
            }
            Action::Close { connection } => {
                if let Some(peer) = peers.get_mut(&connection) {
                    peer.close_after_flush = true;
                }
            }
        }
    }
}

fn other(error: impl std::fmt::Debug) -> io::Error {
    io::Error::other(format!("{error:?}"))
}
