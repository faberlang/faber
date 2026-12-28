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
