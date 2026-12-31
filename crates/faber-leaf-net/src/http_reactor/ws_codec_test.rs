use super::*;

#[test]
fn handshake_client_and_server_round_trip() {
    let mut req = Vec::new();
    let key = build_client_upgrade_request(&mut req, "localhost:8080", "/ws", &[("X-Test", "1")])
        .unwrap();
    assert_eq!(key.len(), 24);
    let req_text = String::from_utf8(req).unwrap();
    assert!(req_text.starts_with("GET /ws HTTP/1.1\r\n"));
    assert!(req_text.contains("Upgrade: websocket\r\n"));
    assert!(req_text.contains("Sec-WebSocket-Version: 13\r\n"));

    let headers = vec![
        ("Upgrade".to_owned(), "websocket".to_owned()),
        ("Connection".to_owned(), "keep-alive, Upgrade".to_owned()),
        ("Sec-WebSocket-Version".to_owned(), "13".to_owned()),
        ("Sec-WebSocket-Key".to_owned(), key.clone()),
    ];
    let accept = validate_server_upgrade_headers(&headers).unwrap();
    let mut resp = Vec::new();
    serialize_server_upgrade_response(&mut resp, &accept, &[]).unwrap();
    assert!(
        String::from_utf8(resp)
            .unwrap()
            .starts_with("HTTP/1.1 101 Switching Protocols\r\n")
    );

    let resp_headers = vec![
        ("Upgrade".to_owned(), "websocket".to_owned()),
        ("Connection".to_owned(), "Upgrade".to_owned()),
        ("Sec-WebSocket-Accept".to_owned(), accept),
    ];
    validate_client_upgrade_response(101, &resp_headers, &key).unwrap();
    assert!(validate_client_upgrade_response(200, &resp_headers, &key).is_err());
    assert!(validate_client_upgrade_response(101, &resp_headers, "wrong").is_err());
}

#[test]
fn frames_one_byte_at_a_time_lengths_7_16_64() {
    let sizes = [0usize, 1, 125, 126, 1024, 70_000];
    let mut wire = Vec::new();
    for &len in &sizes {
        let payload: Vec<u8> = (0..len).map(|i| u8::try_from(i % 251).unwrap()).collect();
        encode_binary(&mut wire, Role::Client, &payload).unwrap();
    }
    let mut dec = WsDecoder::new(Role::Server, DEFAULT_MAX_MESSAGE_BYTES);
    let mut decoded = Vec::new();
    for byte in &wire {
        let mut off = 0;
        if let Some(msg) = dec.feed(std::slice::from_ref(byte), &mut off).unwrap() {
            decoded.push(msg);
        }
        assert_eq!(off, 1);
    }
    assert_eq!(decoded.len(), sizes.len());
    for (msg, &len) in decoded.iter().zip(&sizes) {
        let expected: Vec<u8> = (0..len).map(|i| u8::try_from(i % 251).unwrap()).collect();
        assert_eq!(msg, &WsMessage::Binary(expected));
    }
}

#[test]
fn fragmented_text_with_interleaved_ping_pong_and_close() {
    let mut wire = Vec::new();
    encode_frame(&mut wire, Role::Client, 1, b"hel", false).unwrap();
    encode_ping(&mut wire, Role::Client, b"p1").unwrap();
    encode_frame(&mut wire, Role::Client, 0, b"lo ", false).unwrap();
    encode_pong(&mut wire, Role::Client, b"p2").unwrap();
    encode_frame(&mut wire, Role::Client, 0, "world!".as_bytes(), true).unwrap();
    encode_close(&mut wire, Role::Client, Some(1000), "bye").unwrap();

    let mut dec = WsDecoder::new(Role::Server, 1024);
    let mut out = Vec::new();
    let mut off = 0;
    while let Some(msg) = dec.feed(&wire, &mut off).unwrap() {
        out.push(msg);
    }
    assert_eq!(off, wire.len());
    assert_eq!(
        out,
        vec![
            WsMessage::Ping(b"p1".to_vec()),
            WsMessage::Pong(b"p2".to_vec()),
            WsMessage::Text("hello world!".to_owned()),
            WsMessage::Close {
                code: Some(1000),
                reason: "bye".to_owned(),
            },
        ]
    );
}

#[test]
fn strict_mask_rsv_control_utf8_and_size_validation() {
    // Unmasked client frame rejected by server.
    let mut server_dec = WsDecoder::new(Role::Server, 1024);
    assert!(server_dec.feed(&[0x81, 0x00], &mut 0).is_err());

    // Masked server frame rejected by client.
    let mut client_dec = WsDecoder::new(Role::Client, 1024);
    assert!(client_dec.feed(&[0x81, 0x80, 0, 0, 0, 0], &mut 0).is_err());

    // Non-zero RSV bits rejected.
    let mut rsv_dec = WsDecoder::new(Role::Client, 1024);
    assert!(rsv_dec.feed(&[0xC1, 0x00], &mut 0).is_err());

    // Fragmented ping rejected.
    let mut frag_ctrl = WsDecoder::new(Role::Client, 1024);
    assert!(frag_ctrl.feed(&[0x09, 0x00], &mut 0).is_err());

    // Control frame > 125 bytes rejected.
    let mut big_ctrl = WsDecoder::new(Role::Client, 1024);
    assert!(big_ctrl.feed(&[0x89, 126, 0, 126], &mut 0).is_err());

    // Invalid UTF-8 in text frame rejected.
    let mut utf8_dec = WsDecoder::new(Role::Client, 1024);
    assert_eq!(
        utf8_dec.feed(&[0x81, 0x02, 0xff, 0xfe], &mut 0),
        Err(WsError::InvalidUtf8)
    );

    // Invalid close code rejected.
    let mut close_dec = WsDecoder::new(Role::Client, 1024);
    assert!(close_dec.feed(&[0x88, 0x02, 0x03, 0xec], &mut 0).is_err()); // 1004

    // Length-1 close payload rejected.
    let mut close1 = WsDecoder::new(Role::Client, 1024);
    assert!(close1.feed(&[0x88, 0x01, 0x00], &mut 0).is_err());

    // Message exceeding max_message_bytes rejected.
    let mut small = WsDecoder::new(Role::Client, 4);
    assert_eq!(
        small.feed(&[0x82, 0x05, 1, 2, 3, 4, 5], &mut 0),
        Err(WsError::MessageTooLarge)
    );

    // Client round-trip decoding server unmasked frames.
    let mut wire = Vec::new();
    encode_text(&mut wire, Role::Server, "pong-text").unwrap();
    let mut cli = WsDecoder::new(Role::Client, 1024);
    assert_eq!(
        cli.feed(&wire, &mut 0).unwrap(),
        Some(WsMessage::Text("pong-text".to_owned()))
    );
}
