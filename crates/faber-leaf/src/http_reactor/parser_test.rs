use super::*;

fn default_cfg() -> HttpParserConfig {
    HttpParserConfig::default()
}

#[test]
fn request_parse_one_byte_at_a_time_with_content_length_and_pipeline() {
    let raw = b"POST /upload HTTP/1.1\r\nHost: example.com\r\nContent-Length: 5\r\nX-Raw: \xff\xfe\r\n\r\nhelloGET /next HTTP/1.1\r\nHost: example.com\r\n\r\n";
    let mut parser = HttpHeadParser::new(default_cfg());
    let mut head = None;
    let mut head_end = 0;
    for end in 1..=raw.len() {
        if let Some((parsed, pos)) = parser.parse_request(&raw[..end]).unwrap() {
            head = Some(parsed);
            head_end = pos;
            break;
        }
    }
    let head = head.unwrap();
    assert_eq!(head.version, 1);
    assert_eq!(head.method, "POST");
    assert_eq!(head.target, "/upload");
    assert_eq!(head.body_mode, BodyMode::ContentLength(5));
    assert!(head.keep_alive);
    assert_eq!(
        head.headers
            .iter()
            .find(|(n, _)| n == "X-Raw")
            .unwrap()
            .1
            .as_slice(),
        b"\xff\xfe"
    );

    let mut decoder = HttpBodyDecoder::new(head.body_mode, default_cfg());
    let mut body = Vec::new();
    let rest = &raw[head_end..];
    let mut consumed = 0;
    let mut leftover_at = None;
    while consumed < rest.len() {
        let mut offset = 0;
        let step = decoder
            .feed_body(&rest[consumed..=consumed], &mut offset)
            .unwrap();
        consumed += offset;
        match step {
            BodyStep::Chunk(chunk) => body.extend_from_slice(&chunk),
            BodyStep::Done { leftover_offset } => {
                leftover_at = Some(consumed - offset + leftover_offset);
                break;
            }
            BodyStep::NeedMore => {}
        }
    }
    assert_eq!(body, b"hello");
    assert_eq!(
        &rest[leftover_at.unwrap()..],
        b"GET /next HTTP/1.1\r\nHost: example.com\r\n\r\n"
    );
}

#[test]
fn chunked_request_one_byte_at_a_time_with_extensions_trailers_and_pipeline() {
    let raw = b"POST /chunk HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n5;ext=\"a\\;b\"\r\nhello\r\n6;foo=bar\r\n\x00\xfforld\r\n0\r\nX-Trailer: val\r\n\r\nGET /after HTTP/1.1\r\nHost: localhost\r\n\r\n";
    let mut parser = HttpHeadParser::new(default_cfg());
    let (head, head_end) = parser.parse_request(raw).unwrap().unwrap();
    assert_eq!(head.body_mode, BodyMode::Chunked);

    let mut decoder = HttpBodyDecoder::new(head.body_mode, default_cfg());
    let mut body = Vec::new();
    let rest = &raw[head_end..];
    let mut done_at = None;
    for (i, byte) in rest.iter().enumerate() {
        let slice = std::slice::from_ref(byte);
        let mut off = 0;
        match decoder.feed_body(slice, &mut off).unwrap() {
            BodyStep::Chunk(c) => body.extend_from_slice(&c),
            BodyStep::Done { leftover_offset } => {
                done_at = Some(i + leftover_offset);
                break;
            }
            BodyStep::NeedMore => {}
        }
    }
    assert_eq!(body, b"hello\x00\xfforld");
    assert_eq!(
        &rest[done_at.unwrap()..],
        b"GET /after HTTP/1.1\r\nHost: localhost\r\n\r\n"
    );
}

#[test]
fn chunked_body_empty_trailers_and_pipelined_tail_single_call() {
    let wire = b"3\r\nabc\r\n2\r\nde\r\n0\r\n\r\nNEXT";
    let mut decoder = HttpBodyDecoder::new(BodyMode::Chunked, default_cfg());
    let mut body = Vec::new();
    let leftover = decoder.push_and_collect(wire, &mut body).unwrap().unwrap();
    assert_eq!(body, b"abcde");
    assert_eq!(&wire[leftover..], b"NEXT");
}

#[test]
fn strict_rfc9112_request_rejections() {
    let bad_cases: &[&[u8]] = &[
        b"GET / HTTP/1.1\nHost: a\r\n\r\n",
        b"GET / HTTP/1.1\r\nHost: a\rX-Bad: 1\r\n\r\n",
        b"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: 1\r\nContent-Length: 1\r\n\r\n",
        b"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: +1\r\n\r\n",
        b"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: 1\r\nTransfer-Encoding: chunked\r\n\r\n",
        b"POST / HTTP/1.0\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n",
        b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: gzip\r\n\r\n",
        b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n",
    ];
    for raw in bad_cases {
        let mut parser = HttpHeadParser::new(default_cfg());
        assert!(
            parser.parse_request(raw).is_err(),
            "expected error for {raw:?}"
        );
    }
}

#[test]
fn rejects_header_and_body_limits_and_bad_chunks() {
    let tiny = HttpParserConfig {
        max_header_bytes: 32,
        max_body_bytes: 4,
    };
    let mut parser = HttpHeadParser::new(tiny);
    assert_eq!(
        parser.parse_request(b"GET /very-long-path HTTP/1.1\r\nHost: example.com\r\n\r\n"),
        Err(ParseError::HeadersTooLarge)
    );
    let body_tiny = HttpParserConfig {
        max_header_bytes: 128,
        max_body_bytes: 4,
    };
    let mut parser2 = HttpHeadParser::new(body_tiny);
    assert_eq!(
        parser2.parse_request(b"POST / HTTP/1.1\r\nContent-Length: 5\r\n\r\n"),
        Err(ParseError::BodyTooLarge)
    );
    let mut dec = HttpBodyDecoder::new(BodyMode::Chunked, body_tiny);
    let mut out = Vec::new();
    assert_eq!(
        dec.push_and_collect(b"5\r\nhello\r\n0\r\n\r\n", &mut out),
        Err(ParseError::BodyTooLarge)
    );
    let mut dec_bad = HttpBodyDecoder::new(BodyMode::Chunked, default_cfg());
    assert!(
        dec_bad
            .push_and_collect(b"3\r\nabcXX0\r\n\r\n", &mut out)
            .is_err()
    );
    let mut dec_ext = HttpBodyDecoder::new(BodyMode::Chunked, default_cfg());
    assert!(
        dec_ext
            .push_and_collect(b"1;bad ext\r\na\r\n0\r\n\r\n", &mut out)
            .is_err()
    );
}

#[test]
fn serializers_and_response_parser_round_trip() {
    let mut req_buf = Vec::new();
    serialize_request_head(
        &mut req_buf,
        "POST",
        "/items?a=1",
        &[("Host", "example.com"), ("Content-Length", "999")],
        Some(5),
        false,
    )
    .unwrap();
    req_buf.extend_from_slice(b"hello");
    let mut parser = HttpHeadParser::new(default_cfg());
    let (head, end) = parser.parse_request(&req_buf).unwrap().unwrap();
    assert_eq!(head.method, "POST");
    assert_eq!(head.target, "/items?a=1");
    assert!(!head.keep_alive);
    assert_eq!(head.body_mode, BodyMode::ContentLength(5));
    assert_eq!(&req_buf[end..], b"hello");

    let mut resp_buf = Vec::new();
    serialize_response_head(
        &mut resp_buf,
        204,
        &[("X-Ok", "yes"), ("Content-Length", "42")],
        Some(42),
        ResponseFraming::default(),
    )
    .unwrap();
    parser.reset();
    let (resp, _) = parser.parse_response(&resp_buf, false).unwrap().unwrap();
    assert_eq!(resp.status, 204);
    assert_eq!(resp.body_mode, BodyMode::None);

    let mut head_resp = Vec::new();
    serialize_response_head(
        &mut head_resp,
        200,
        &[],
        Some(128),
        ResponseFraming {
            head_request: true,
            ..ResponseFraming::default()
        },
    )
    .unwrap();
    parser.reset();
    let (resp_head, _) = parser.parse_response(&head_resp, true).unwrap().unwrap();
    assert_eq!(resp_head.body_mode, BodyMode::None);

    let mut chunk_resp = Vec::new();
    serialize_response_head(
        &mut chunk_resp,
        200,
        &[("Connection", "keep-alive, x-custom")],
        None,
        ResponseFraming {
            chunked: true,
            connection: ConnectionDirective::Close,
            ..ResponseFraming::default()
        },
    )
    .unwrap();
    let start = chunk_resp.len();
    serialize_chunk(&mut chunk_resp, b"hi");
    serialize_chunk(&mut chunk_resp, b"");
    serialize_final_chunk(&mut chunk_resp);
    let mut dec = HttpBodyDecoder::new(BodyMode::Chunked, default_cfg());
    let mut body = Vec::new();
    dec.push_and_collect(&chunk_resp[start..], &mut body)
        .unwrap()
        .unwrap();
    assert_eq!(body, b"hi");
    let head_str = String::from_utf8(chunk_resp[..start].to_vec()).unwrap();
    assert!(head_str.contains("Connection: close\r\n"));
    assert!(head_str.contains("Connection: x-custom\r\n"));
    assert!(!head_str.contains("keep-alive"));

    let mut bad = Vec::new();
    assert_eq!(
        serialize_response_head(&mut bad, 99, &[], None, ResponseFraming::default()),
        Err(ParseError::InvalidStatus(99))
    );
    assert_eq!(
        serialize_response_head(
            &mut bad,
            200,
            &[("X-Bad", "a\r\nb")],
            None,
            ResponseFraming::default()
        ),
        Err(ParseError::InvalidHeader("invalid HTTP header"))
    );

    let mut http10 = Vec::new();
    serialize_response_head(
        &mut http10,
        200,
        &[],
        Some(3),
        ResponseFraming {
            http10: true,
            connection: ConnectionDirective::KeepAlive,
            ..ResponseFraming::default()
        },
    )
    .unwrap();
    assert!(
        String::from_utf8(http10)
            .unwrap()
            .contains("Connection: keep-alive\r\n")
    );
}

#[test]
fn response_transfer_coding_and_framing_controls() {
    let parse = |raw: &[u8], is_head: bool, cfg: HttpParserConfig| {
        let mut parser = HttpHeadParser::new(cfg);
        parser.parse_response(raw, is_head)
    };

    // Supported single `chunked` coding (exact and case-insensitive with OWS).
    for raw in [
        &b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"[..],
        &b"HTTP/1.1 200 OK\r\nTransfer-Encoding:  CHUNKED \t\r\n\r\n"[..],
    ] {
        let (head, _) = parse(raw, false, default_cfg()).unwrap().unwrap();
        assert_eq!(head.body_mode, BodyMode::Chunked, "for {raw:?}");
        assert!(head.keep_alive, "for {raw:?}");
    }

    // Rejected transfer-coding sequences and framing conflicts.
    let bad_cases: &[&[u8]] = &[
        // Malformed codings
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: \r\n\r\n",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding:  \t \r\n\r\n",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: ,\r\n\r\n",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: , chunked\r\n\r\n",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked, \r\n\r\n",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked;ext=1\r\n\r\n",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chu nked\r\n\r\n",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: \xff\r\n\r\n",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: \r\n\r\n",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: \r\nTransfer-Encoding: chunked\r\n\r\n",
        // Unsupported codings (single or before final chunked)
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip\r\n\r\n",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: deflate\r\n\r\n",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: identity\r\n\r\n",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip, chunked\r\n\r\n",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip\r\nTransfer-Encoding: chunked\r\n\r\n",
        // Repeated codings
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked, chunked\r\n\r\n",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip, gzip\r\n\r\n",
        // Non-final chunked
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked, gzip\r\n\r\n",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: identity\r\n\r\n",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: gzip\r\n\r\n",
        // Transfer coding with Content-Length
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n",
        b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nTransfer-Encoding: chunked\r\n\r\n",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 0\r\n\r\n",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip\r\nContent-Length: 5\r\n\r\n",
        b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nTransfer-Encoding: gzip\r\n\r\n",
        // Transfer coding in HTTP/1.0
        b"HTTP/1.0 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n",
        b"HTTP/1.0 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n",
        // Conflicting duplicate Content-Length
        b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nContent-Length: 6\r\n\r\n",
    ];
    for raw in bad_cases {
        let res = parse(raw, false, default_cfg());
        assert!(
            matches!(res, Err(ParseError::InvalidFraming(_))),
            "expected InvalidFraming for {raw:?}, got {res:?}"
        );
    }
    assert!(matches!(
        parse(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\x0b\r\n\r\n",
            false,
            default_cfg()
        ),
        Err(ParseError::MalformedHead(_))
    ));

    // Fixed-length controls (including duplicate identical lengths and body bound).
    let (fixed, _) = parse(
        b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\n",
        false,
        default_cfg(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(fixed.body_mode, BodyMode::ContentLength(5));
    assert!(fixed.keep_alive);

    let (dup_same, _) = parse(
        b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nContent-Length: 5\r\n\r\n",
        false,
        default_cfg(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(dup_same.body_mode, BodyMode::ContentLength(5));

    let (zero_len, _) = parse(
        b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n",
        false,
        default_cfg(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(zero_len.body_mode, BodyMode::None);
    assert!(zero_len.keep_alive);

    let tiny = HttpParserConfig {
        max_header_bytes: 128,
        max_body_bytes: 4,
    };
    assert_eq!(
        parse(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\n", false, tiny),
        Err(ParseError::BodyTooLarge)
    );

    // EOF controls.
    for raw in [
        &b"HTTP/1.1 200 OK\r\n\r\n"[..],
        &b"HTTP/1.0 200 OK\r\nConnection: keep-alive\r\n\r\n"[..],
    ] {
        let (eof_head, _) = parse(raw, false, default_cfg()).unwrap().unwrap();
        assert_eq!(eof_head.body_mode, BodyMode::UntilEof, "for {raw:?}");
        assert!(!eof_head.keep_alive, "for {raw:?}");
    }

    // Bodyless controls.
    for (raw, is_head) in [
        (&b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\n"[..], true),
        (
            &b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked, gzip\r\n\r\n"[..],
            true,
        ),
        (
            &b"HTTP/1.1 100 Continue\r\nTransfer-Encoding: gzip\r\n\r\n"[..],
            false,
        ),
        (
            &b"HTTP/1.1 204 No Content\r\nContent-Length: 42\r\n\r\n"[..],
            false,
        ),
        (
            &b"HTTP/1.1 304 Not Modified\r\nTransfer-Encoding: chunked, gzip\r\n\r\n"[..],
            false,
        ),
    ] {
        let (bodyless, _) = parse(raw, is_head, default_cfg()).unwrap().unwrap();
        assert_eq!(bodyless.body_mode, BodyMode::None, "for {raw:?}");
    }
}
