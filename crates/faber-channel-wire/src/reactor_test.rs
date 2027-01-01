#[cfg(unix)]
use super::{Event, Reactor};
#[cfg(unix)]
use crate::sys::{
    DEFAULT_UDS_BUF_BYTES, close_fd, current_rss_bytes, current_uid, drain_wake, make_wake_pipe,
    peer_uid, raise_nofile_soft_limit, trigger_wake, tune_socket_buffers,
};

#[cfg(unix)]
#[test]
fn wake_pipe_fires_readable_event() {
    let mut reactor = Reactor::new().unwrap();
    let (rx, tx) = make_wake_pipe().unwrap();
    reactor.add_read(rx, 42).unwrap();

    let mut events = Vec::<Event>::new();
    reactor.wait(&mut events, Some(0)).unwrap();
    assert_eq!(events, []);

    trigger_wake(tx);
    reactor.wait(&mut events, Some(200)).unwrap();
    assert!(events.iter().any(|ev| ev.token == 42 && ev.is_readable()));

    drain_wake(rx);
    reactor.del_read(rx);
    close_fd(rx);
    close_fd(tx);
}

#[cfg(unix)]
#[test]
fn unix_stream_peer_uid_and_buffers_and_rss() {
    use std::os::unix::io::AsRawFd;
    use std::os::unix::net::UnixStream;

    let (a, b) = UnixStream::pair().unwrap();
    tune_socket_buffers(a.as_raw_fd(), DEFAULT_UDS_BUF_BYTES);
    tune_socket_buffers(b.as_raw_fd(), DEFAULT_UDS_BUF_BYTES);

    let me = current_uid();
    assert_eq!(peer_uid(a.as_raw_fd()).unwrap(), me);
    assert_eq!(peer_uid(b.as_raw_fd()).unwrap(), me);
    assert!(current_rss_bytes() > 0);
    assert!(raise_nofile_soft_limit(256).unwrap() >= 256);
}

#[cfg(unix)]
#[test]
fn max_timeout_wait_wakes_without_einval() {
    let mut reactor = Reactor::new().unwrap();
    let (rx, tx) = make_wake_pipe().unwrap();
    reactor.add_read(rx, 7).unwrap();

    trigger_wake(tx);
    let mut events = Vec::<Event>::new();
    reactor.wait(&mut events, Some(u64::MAX)).unwrap();
    assert!(events.iter().any(|ev| ev.token == 7 && ev.is_readable()));

    drain_wake(rx);
    reactor.del_read(rx);
    close_fd(rx);
    close_fd(tx);
}

#[cfg(unix)]
#[test]
fn registration_operations_are_idempotent() {
    use std::os::unix::io::AsRawFd;
    use std::os::unix::net::UnixStream;

    let mut reactor = Reactor::new().unwrap();
    let (a, b) = UnixStream::pair().unwrap();
    let fd = a.as_raw_fd();

    reactor.add_read(fd, 11).unwrap();
    reactor.add_read(fd, 11).unwrap();

    reactor.set_write(fd, 11, true).unwrap();
    reactor.set_write(fd, 11, true).unwrap();

    let mut events = Vec::<Event>::new();
    reactor.wait(&mut events, Some(200)).unwrap();
    assert!(events.iter().any(|ev| ev.token == 11 && ev.is_writable()));

    reactor.set_write(fd, 11, false).unwrap();
    reactor.set_write(fd, 11, false).unwrap();

    reactor.del_read(fd);
    reactor.del_read(fd);

    drop(b);
    reactor.wait(&mut events, Some(0)).unwrap();
    assert_eq!(events, []);
}

#[cfg(unix)]
#[test]
fn unix_stream_peer_close_delivers_hup() {
    use std::os::unix::io::AsRawFd;
    use std::os::unix::net::UnixStream;

    let mut reactor = Reactor::new().unwrap();
    let (a, b) = UnixStream::pair().unwrap();
    let fd = a.as_raw_fd();
    reactor.add_read(fd, 99).unwrap();

    let mut events = Vec::<Event>::new();
    reactor.wait(&mut events, Some(0)).unwrap();
    assert_eq!(events, []);

    drop(b);
    reactor.wait(&mut events, Some(200)).unwrap();
    assert!(
        events
            .iter()
            .any(|ev| ev.token == 99 && ev.is_readable() && ev.is_hup())
    );

    reactor.del_read(fd);
}
