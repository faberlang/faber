//! Chunked client request bodies; successful finish returns a pending response handle.
use super::*;

pub(super) fn open(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "http:upload_open";
    let mut opener = opener_from_args(args)?;
    if !opener.body.is_empty()
        || opener.headers.iter().any(|(name, _)| {
            name.eq_ignore_ascii_case("content-length")
                || name.eq_ignore_ascii_case("transfer-encoding")
        })
    {
        return Err(LeafError::invalid_argument(
            ROUTE,
            "upload controls body framing",
        ));
    }
    opener
        .headers
        .push(("Transfer-Encoding".into(), "chunked".into()));
    let stream = send_request(&opener)?;
    Ok(Reply::Int(insert_handle(Handle::ClientUpload { stream })))
}

fn take(id: i64, route: &'static str) -> Result<IoStream, LeafError> {
    with_handles(|map| match map.remove(&id) {
        Some(Handle::ClientUpload { stream }) => Ok(stream),
        Some(other) => {
            map.insert(id, other);
            Err(LeafError::invalid_argument(route, "id is not an upload"))
        }
        None => Err(LeafError::closed(route, "upload closed")),
    })
}

pub(super) fn chunk(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "http:upload_chunk";
    let id = expect_int(ROUTE, args, 0, "upload")?;
    let data = args.get(1).map(body_from_arg).unwrap_or_default();
    if data.len() > DEFAULT_MAX_BODY {
        return Err(LeafError::invalid_argument(ROUTE, "chunk exceeds 1 MiB"));
    }
    let mut stream = take(id, ROUTE)?;
    if !data.is_empty() {
        write_chunk(&mut stream, &data)?;
        stream
            .flush()
            .map_err(|err| LeafError::from_io(ROUTE, "", &err))?;
    }
    with_handles(|map| {
        map.insert(id, Handle::ClientUpload { stream });
    });
    Ok(Reply::Unit)
}

pub(super) fn finish(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "http:upload_finish";
    let id = expect_int(ROUTE, args, 0, "upload")?;
    let mut stream = take(id, ROUTE)?;
    write_chunk(&mut stream, &[])?;
    stream
        .flush()
        .map_err(|err| LeafError::from_io(ROUTE, "", &err))?;
    Ok(Reply::Int(insert_handle(Handle::ClientPending { stream })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::thread;

    #[test]
    fn streamed_and_aborted_uploads() {
        let _guard = crate::test_support::handle_table_guard();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
            let mut bodies = Vec::new();
            for _ in 0..2 {
                let (socket, _) = listener.accept().unwrap();
                socket
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                let mut reader = BufReader::new(socket);
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" {
                        break;
                    }
                }
                let mut body = Vec::new();
                let complete = loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap() == 0 {
                        break false;
                    }
                    let n = usize::from_str_radix(line.trim(), 16).unwrap();
                    if n == 0 {
                        break true;
                    }
                    let mut chunk = vec![0; n];
                    reader.read_exact(&mut chunk).unwrap();
                    body.extend(chunk);
                    let mut crlf = [0; 2];
                    reader.read_exact(&mut crlf).unwrap();
                };
                bodies.push((body, complete));
            }
            bodies
        });
        let call = |route, args: &[Arg]| serve(route, args).unwrap().unwrap();
        for abort in [false, true] {
            let Reply::Int(id) = call(
                "http:upload_open",
                &[
                    Arg::Str("POST".into()),
                    Arg::Str(format!("http://127.0.0.1:{port}/")),
                ],
            ) else {
                panic!()
            };
            for chunk in [b"one".as_slice(), b"two", b"three"] {
                call(
                    "http:upload_chunk",
                    &[Arg::Int(id), Arg::Bytes(chunk.to_vec())],
                );
            }
            if abort {
                call("http:stop", &[Arg::Int(id)]);
            } else {
                call("http:upload_finish", &[Arg::Int(id)]);
            }
        }
        let bodies = server.join().unwrap();
        for (index, (body, complete)) in bodies.iter().enumerate() {
            let mut actual = crate::sha256::Sha256::new();
            actual.update(body);
            assert_eq!(actual.finalize(), {
                let mut h = crate::sha256::Sha256::new();
                h.update(b"onetwothree");
                h.finalize()
            });
            assert_eq!(*complete, index == 0);
        }
    }

    fn read_chunked_request(reader: &mut BufReader<TcpStream>) -> (Vec<u8>, bool) {
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            if line == "\r\n" {
                break;
            }
        }
        let mut body = Vec::new();
        let complete = loop {
            let mut line = String::new();
            if reader.read_line(&mut line).unwrap() == 0 {
                break false;
            }
            let n = usize::from_str_radix(line.trim(), 16).unwrap();
            if n == 0 {
                break true;
            }
            let mut chunk = vec![0; n];
            reader.read_exact(&mut chunk).unwrap();
            body.extend(chunk);
            let mut crlf = [0; 2];
            reader.read_exact(&mut crlf).unwrap();
        };
        (body, complete)
    }

    #[test]
    fn upload_open_rejects_body_and_framing_headers() {
        let url = "http://127.0.0.1:1/".to_owned();
        for body in [Arg::Str("hello".into()), Arg::Bytes(vec![1, 2, 3])] {
            let err = serve(
                "http:upload_open",
                &[
                    Arg::Str("POST".into()),
                    Arg::Str(url.clone()),
                    Arg::Nil,
                    body,
                ],
            )
            .unwrap()
            .unwrap_err();
            assert_eq!(err.kind(), crate::LeafErrorKind::InvalidArgument);
            assert_eq!(err.route(), "http:upload_open");
        }
        for (name, value) in [
            ("Content-Length", "0"),
            ("content-length", "5"),
            ("CoNtEnT-lEnGtH", "1"),
            ("Transfer-Encoding", "chunked"),
            ("transfer-encoding", "gzip"),
            ("TRANSFER-ENCODING", "chunked"),
        ] {
            let headers = Arg::Map(vec![(name.into(), Arg::Str(value.into()))]);
            let err = serve(
                "http:upload_open",
                &[Arg::Str("POST".into()), Arg::Str(url.clone()), headers],
            )
            .unwrap()
            .unwrap_err();
            assert_eq!(
                err.kind(),
                crate::LeafErrorKind::InvalidArgument,
                "expected InvalidArgument for header {name}"
            );
            assert_eq!(err.route(), "http:upload_open");
        }
    }

    #[test]
    fn upload_rejects_wrong_kind_and_closed_ids() {
        let _guard = crate::test_support::handle_table_guard();
        let Reply::Int(agent_id) = serve("http:agent", &[]).unwrap().unwrap() else {
            panic!("expected agent id")
        };
        for (route, args) in [
            (
                "http:upload_chunk",
                vec![Arg::Int(agent_id), Arg::Bytes(b"x".to_vec())],
            ),
            ("http:upload_finish", vec![Arg::Int(agent_id)]),
        ] {
            let err = serve(route, &args).unwrap().unwrap_err();
            assert_eq!(err.kind(), crate::LeafErrorKind::InvalidArgument);
            assert_eq!(err.route(), route);
        }
        assert!(with_handles(|map| map.contains_key(&agent_id)));
        serve("http:stop", &[Arg::Int(agent_id)]).unwrap().unwrap();

        let unknown_id = i64::MAX;
        for (route, args) in [
            (
                "http:upload_chunk",
                vec![Arg::Int(unknown_id), Arg::Bytes(b"x".to_vec())],
            ),
            ("http:upload_finish", vec![Arg::Int(unknown_id)]),
        ] {
            let err = serve(route, &args).unwrap().unwrap_err();
            assert_eq!(err.kind(), crate::LeafErrorKind::Closed);
            assert_eq!(err.route(), route);
        }

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
            for _ in 0..2 {
                let (socket, _) = listener.accept().unwrap();
                socket
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                let mut reader = BufReader::new(socket);
                let _ = read_chunked_request(&mut reader);
            }
        });
        let url = format!("http://127.0.0.1:{port}/");

        let Reply::Int(finished_id) = serve(
            "http:upload_open",
            &[Arg::Str("POST".into()), Arg::Str(url.clone())],
        )
        .unwrap()
        .unwrap() else {
            panic!("expected upload id")
        };
        let Reply::Int(pending_id) = serve("http:upload_finish", &[Arg::Int(finished_id)])
            .unwrap()
            .unwrap()
        else {
            panic!("expected pending id")
        };
        serve("http:stop", &[Arg::Int(pending_id)])
            .unwrap()
            .unwrap();
        for (route, args) in [
            (
                "http:upload_chunk",
                vec![Arg::Int(finished_id), Arg::Bytes(b"x".to_vec())],
            ),
            ("http:upload_finish", vec![Arg::Int(finished_id)]),
        ] {
            let err = serve(route, &args).unwrap().unwrap_err();
            assert_eq!(err.kind(), crate::LeafErrorKind::Closed);
            assert_eq!(err.route(), route);
        }

        let Reply::Int(aborted_id) = serve(
            "http:upload_open",
            &[Arg::Str("POST".into()), Arg::Str(url)],
        )
        .unwrap()
        .unwrap() else {
            panic!("expected upload id")
        };
        serve("http:stop", &[Arg::Int(aborted_id)])
            .unwrap()
            .unwrap();
        for (route, args) in [
            (
                "http:upload_chunk",
                vec![Arg::Int(aborted_id), Arg::Bytes(b"x".to_vec())],
            ),
            ("http:upload_finish", vec![Arg::Int(aborted_id)]),
        ] {
            let err = serve(route, &args).unwrap().unwrap_err();
            assert_eq!(err.kind(), crate::LeafErrorKind::Closed);
            assert_eq!(err.route(), route);
        }
        server.join().unwrap();
    }

    #[test]
    fn upload_chunk_rejects_oversized_without_closing() {
        let _guard = crate::test_support::handle_table_guard();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
            let (socket, _) = listener.accept().unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut reader = BufReader::new(socket);
            read_chunked_request(&mut reader)
        });
        let Reply::Int(id) = serve(
            "http:upload_open",
            &[
                Arg::Str("POST".into()),
                Arg::Str(format!("http://127.0.0.1:{port}/")),
            ],
        )
        .unwrap()
        .unwrap() else {
            panic!("expected upload id")
        };
        serve(
            "http:upload_chunk",
            &[Arg::Int(id), Arg::Bytes(b"before".to_vec())],
        )
        .unwrap()
        .unwrap();
        let err = serve(
            "http:upload_chunk",
            &[Arg::Int(id), Arg::Bytes(vec![b'x'; DEFAULT_MAX_BODY + 1])],
        )
        .unwrap()
        .unwrap_err();
        assert_eq!(err.kind(), crate::LeafErrorKind::InvalidArgument);
        assert_eq!(err.route(), "http:upload_chunk");
        serve(
            "http:upload_chunk",
            &[Arg::Int(id), Arg::Bytes(b"-after".to_vec())],
        )
        .unwrap()
        .unwrap();
        let Reply::Int(pending_id) = serve("http:upload_finish", &[Arg::Int(id)])
            .unwrap()
            .unwrap()
        else {
            panic!("expected pending id")
        };
        serve("http:stop", &[Arg::Int(pending_id)])
            .unwrap()
            .unwrap();
        let (body, complete) = server.join().unwrap();
        assert_eq!(body, b"before-after");
        assert!(complete);
    }
}
