#[cfg(unix)]
mod unix_tests {
    use super::super::*;
    use crate::http_reactor::slab::ByteQueue;
    use faber_channel_wire::sys::close_fd;
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::os::unix::io::FromRawFd;

    #[test]
    fn tcp_bind_accept_connect_ipv4_and_reuse_port() {
        ignore_sigpipe();
        let (l1, addr) = bind_tcp_listener("127.0.0.1", 0, 128, true).unwrap();
        assert_ne!(addr.port(), 0);
        // Second listener with SO_REUSEPORT binds the same ephemeral port on Unix.
        let (l2, addr2) = bind_tcp_listener("127.0.0.1", addr.port(), 128, true).unwrap();
        assert_eq!(addr2, addr);

        assert!(accept_nonblocking(l1).unwrap().is_none());

        let (client_fd, _done) = connect_tcp_nonblocking(addr).unwrap();
        let mut accepted = None;
        for _ in 0..200 {
            if let Some(pair) = accept_nonblocking(l1).unwrap() {
                accepted = Some(pair);
                break;
            }
            if let Some(pair) = accept_nonblocking(l2).unwrap() {
                accepted = Some(pair);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let (server_fd, _peer) = accepted.unwrap();
        check_connect_complete(client_fd).unwrap();

        close_fd(server_fd);
        close_fd(client_fd);
        close_fd(l2);
        close_fd(l1);
    }

    #[test]
    fn ipv6_loopback_bind_when_available() {
        match bind_tcp_listener("[::1]", 0, 64, false) {
            Ok((fd, addr)) => {
                assert!(addr.is_ipv6());
                assert_ne!(addr.port(), 0);
                close_fd(fd);
            }
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::AddrNotAvailable | io::ErrorKind::Unsupported
                ) => {}
            Err(err) => assert_eq!(
                err.kind(),
                io::ErrorKind::AddrNotAvailable,
                "unexpected: {err}"
            ),
        }
    }

    #[test]
    fn fd_limit_and_transient_error_classification() {
        assert!(is_fd_limit_error(&io::Error::from_raw_os_error(
            libc::EMFILE
        )));
        assert!(is_fd_limit_error(&io::Error::from_raw_os_error(
            libc::ENFILE
        )));
        assert!(!is_fd_limit_error(&io::Error::from_raw_os_error(
            libc::EAGAIN
        )));
        assert!(is_transient_accept_error(&io::Error::from_raw_os_error(
            libc::ECONNABORTED
        )));
    }

    #[test]
    fn async_tls13_nonblocking_loopback_with_rcgen() {
        ignore_sigpipe();
        let certified = rcgen::generate_simple_self_signed(vec!["localhost".to_owned()]).unwrap();
        let cert_pem = certified.cert.pem();
        let key_pem = certified.key_pair.serialize_pem();

        let server_cfg = build_http_server_tls(&cert_pem, &key_pem, None).unwrap();
        let client_cfg = build_http_client_tls(Some(&cert_pem)).unwrap();

        let (listener_fd, addr) = bind_tcp_listener("127.0.0.1", 0, 64, false).unwrap();
        let (client_fd, _done) = connect_tcp_nonblocking(addr).unwrap();
        let mut server_fd = None;
        for _ in 0..200 {
            if let Some((fd, _)) = accept_nonblocking(listener_fd).unwrap() {
                server_fd = Some(fd);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let server_fd = server_fd.unwrap();
        check_connect_complete(client_fd).unwrap();

        let mut server = AsyncTlsStream::new_server(server_fd, server_cfg).unwrap();
        let mut client = AsyncTlsStream::new_client(client_fd, client_cfg, "localhost").unwrap();

        let mut c_out = ByteQueue::new();
        c_out.push_slice(b"GET /tls HTTP/1.1\r\nHost: localhost\r\n\r\n");
        let mut s_in = Vec::new();
        let mut s_out = ByteQueue::new();
        let mut c_in = Vec::new();
        let mut replied = false;

        for _ in 0..200 {
            client.drive_write(&mut c_out).unwrap();
            server.drive_read(&mut s_in, 4096).unwrap();
            if !replied && s_in.ends_with(b"\r\n\r\n") {
                s_out.push_slice(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok");
                replied = true;
            }
            server.drive_write(&mut s_out).unwrap();
            client.drive_read(&mut c_in, 4096).unwrap();
            if c_in.ends_with(b"ok") {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }

        assert_eq!(s_in, b"GET /tls HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert_eq!(c_in, b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok");

        client.send_close_notify();
        drop(server.drive_read(&mut s_in, 64));

        close_fd(client_fd);
        close_fd(server_fd);
        close_fd(listener_fd);
    }

    #[test]
    fn mtls_server_tls_config_builds_with_ca() {
        let certified = rcgen::generate_simple_self_signed(vec!["localhost".to_owned()]).unwrap();
        let cert_pem = certified.cert.pem();
        let key_pem = certified.key_pair.serialize_pem();
        let cfg = build_http_server_tls(&cert_pem, &key_pem, Some(&cert_pem)).unwrap();
        assert_eq!(cfg.send_tls13_tickets, 0);
        assert!(build_http_server_tls("not a pem", &key_pem, None).is_err());
    }

    #[test]
    fn blocking_smoke_via_from_raw_fd_preserves_data() {
        let (listener_fd, addr) = bind_tcp_listener("127.0.0.1", 0, 16, false).unwrap();
        let mut cli = TcpStream::connect(addr).unwrap();
        let mut srv_opt = None;
        for _ in 0..100 {
            if let Some((fd, _)) = accept_nonblocking(listener_fd).unwrap() {
                srv_opt = Some(fd);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let srv_fd = srv_opt.unwrap();
        // SAFETY: `srv_fd` is exclusively owned here and closed when `srv` drops.
        let mut srv = unsafe { TcpStream::from_raw_fd(srv_fd) };
        srv.set_nonblocking(false).unwrap();
        cli.write_all(b"ping").unwrap();
        let mut buf = [0u8; 4];
        srv.read_exact(&mut buf).unwrap();
        assert_eq!(&buf, b"ping");
        close_fd(listener_fd);
    }
}
