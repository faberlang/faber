use super::*;

#[test]
fn partial_checkpoint_restores_every_split_and_coalesced_tail() {
    let frame = RawFrame {
        kind: FrameKind::Item,
        flags: 3,
        ttl: 2,
        hops: 1,
        conv_id: 4,
        seq: 5,
        deadline_ms: 6,
        route: "route/é".into(),
        payload: vec![42; 256 * 1024],
    };
    let mut wire = Vec::new();
    encode_raw_frame(&frame, &mut wire).unwrap();
    let splits = (0..=HEADER_LEN).chain([HEADER_LEN + 1, HEADER_LEN + 7, wire.len() - 1]);
    for split in splits {
        let mut decoder = FrameDecoder::from_partial(&wire[..split]).unwrap();
        assert_eq!(decoder.pending_bytes(), &wire[..split]);
        assert_eq!(decoder.next_frame().unwrap(), None);
        decoder.push(&wire[split..]);
        assert_eq!(decoder.next_frame().unwrap(), Some(frame.clone()));
        assert!(decoder.pending_bytes().is_empty());
    }
    let mut decoder = FrameDecoder::default();
    decoder.push(&wire);
    decoder.push(&wire);
    decoder.push(&wire[..HEADER_LEN + 2]);
    assert_eq!(decoder.next_frame().unwrap(), Some(frame.clone()));
    assert_eq!(decoder.next_frame().unwrap(), Some(frame.clone()));
    assert_eq!(decoder.pending_bytes(), &wire[..HEADER_LEN + 2]);
    let mut restored = FrameDecoder::from_partial(decoder.pending_bytes()).unwrap();
    restored.push(&wire[HEADER_LEN + 2..]);
    assert_eq!(restored.next_frame().unwrap(), Some(frame));
    assert!(restored.pending_bytes().is_empty());
}

#[test]
fn partial_checkpoint_rejects_invalid_prefixes_and_complete_frames() {
    assert!(matches!(
        FrameDecoder::from_partial(b"X"),
        Err(ProtoError::BadMagic(_))
    ));
    assert!(matches!(
        FrameDecoder::from_partial(b"FCH1\xff"),
        Err(ProtoError::InvalidFrameKind(255))
    ));
    let mut wire = Vec::new();
    let frame = RawFrame::with_value(FrameKind::Open, 0, 1, 0, 0, "abc", &Value::Nil);
    encode_raw_frame(&frame, &mut wire).unwrap();
    assert!(matches!(
        FrameDecoder::from_partial(&wire),
        Err(ProtoError::CompleteFrame)
    ));
    let mut invalid = wire.clone();
    invalid[20..22].copy_from_slice(&u16::MAX.to_le_bytes());
    assert!(matches!(
        FrameDecoder::from_partial(&invalid[..22]),
        Err(ProtoError::RouteTooLong(_))
    ));
    invalid = wire.clone();
    invalid[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        FrameDecoder::from_partial(&invalid[..28]),
        Err(ProtoError::PayloadTooLong(_))
    ));
    invalid = wire.clone();
    invalid[HEADER_LEN] = 0xff;
    assert!(matches!(
        FrameDecoder::from_partial(&invalid[..HEADER_LEN + 1]),
        Err(ProtoError::InvalidUtf8)
    ));
}

#[test]
fn round_trip_chunked_frames_all_value_types() {
    let val = Value::Map(vec![
        ("nil".into(), Value::Nil),
        ("bool".into(), Value::Bool(true)),
        ("int".into(), Value::Int(-42_000_000_000)),
        ("float".into(), Value::Float(3.5)),
        ("str".into(), Value::Str("hello channel".into())),
        ("bytes".into(), Value::Bytes(vec![0, 1, 127, 255])),
        (
            "list".into(),
            Value::List(vec![
                Value::Int(1),
                Value::Str("two".into()),
                Value::Bool(false),
            ]),
        ),
        (
            "nested".into(),
            Value::Map(vec![("k".into(), Value::Int(99))]),
        ),
    ]);
    let f1 = RawFrame::with_value(
        FrameKind::Open,
        FLAG_END_STREAM,
        DEFAULT_TTL,
        7,
        0,
        "@org/svc:op",
        &val,
    );
    let f2 = RawFrame {
        kind: FrameKind::WindowUpdate,
        flags: 0,
        ttl: 1,
        hops: 0,
        conv_id: 7,
        seq: 1,
        deadline_ms: 5000,
        route: String::new(),
        payload: encode_window_update(262_144),
    };
    let f3 = RawFrame {
        kind: FrameKind::Done,
        flags: 0,
        ttl: 1,
        hops: 3,
        conv_id: 7,
        seq: 2,
        deadline_ms: 0,
        route: String::new(),
        payload: Vec::new(),
    };

    let mut wire = Vec::new();
    encode_raw_frame(&f1, &mut wire).unwrap();
    encode_raw_frame(&f2, &mut wire).unwrap();
    encode_raw_frame(&f3, &mut wire).unwrap();

    let mut dec = FrameDecoder::default();
    let mut out = Vec::new();
    for chunk in wire.chunks(5) {
        dec.push(chunk);
        while let Some(frame) = dec.next_frame().unwrap() {
            out.push(frame);
        }
    }
    assert_eq!(out, vec![f1.clone(), f2, f3]);
    assert_eq!(out[0].decode_payload().unwrap(), val);
    assert_eq!(decode_window_update(&out[1].payload), Some(262_144));
    assert_eq!(out[2].decode_payload().unwrap(), Value::Nil);
}

#[test]
fn decoder_shrinks_capacity_after_large_frame() {
    let big = RawFrame {
        kind: FrameKind::Item,
        flags: 0,
        ttl: 16,
        hops: 1,
        conv_id: 1,
        seq: 0,
        deadline_ms: 0,
        route: String::new(),
        payload: vec![0xAB; 256 * 1024],
    };
    let mut wire = Vec::new();
    encode_raw_frame(&big, &mut wire).unwrap();

    let mut dec = FrameDecoder::default();
    dec.push(&wire);
    let got = dec.next_frame().unwrap().unwrap();
    assert_eq!(got.payload.len(), 256 * 1024);
    assert!(
        dec.capacity() <= DECODER_SHRINK_THRESHOLD * 2,
        "decoder capacity should shrink after drain, got {}",
        dec.capacity()
    );
}

#[test]
fn rejects_bad_magic_and_invalid_kind_and_deep_values() {
    let mut bad_magic = vec![b'B', b'A', b'D', b'!'];
    bad_magic.resize(HEADER_LEN, 0);
    let mut dec = FrameDecoder::default();
    dec.push(&bad_magic);
    assert!(matches!(dec.next_frame(), Err(ProtoError::BadMagic(_))));

    let mut bad_kind = MAGIC.to_vec();
    bad_kind.push(250);
    bad_kind.resize(HEADER_LEN, 0);
    let mut dec2 = FrameDecoder::default();
    dec2.push(&bad_kind);
    assert_eq!(dec2.next_frame(), Err(ProtoError::InvalidFrameKind(250)));

    // Nest 70 lists (> MAX_VALUE_DEPTH = 64).
    let mut v = Value::Nil;
    for _ in 0..70 {
        v = Value::List(vec![v]);
    }
    let raw = encode_value_vec(&v);
    assert_eq!(decode_value(&raw), Err(ProtoError::DepthExceeded));
}

#[test]
fn value_accessors_read_typed_fields() {
    let v = Value::Map(vec![
        ("name".into(), Value::Str("alpha".into())),
        ("count".into(), Value::Int(12)),
        ("ratio".into(), Value::Float(0.25)),
        ("ok".into(), Value::Bool(true)),
    ]);
    assert_eq!(v.get_str("name"), Some("alpha"));
    assert_eq!(v.get_i64("count"), Some(12));
    assert_eq!(v.get_f64("ratio"), Some(0.25));
    assert_eq!(v.get_bool("ok"), Some(true));
    assert_eq!(v.get_str("missing"), None);
}
