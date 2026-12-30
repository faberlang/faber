use super::*;

#[test]
fn lsa_round_trip() {
    let neighbors = vec![1, 4, 17, 1024];
    let routes = vec!["@mesh/n-0:compute".to_owned(), "@mesh/pool:work".to_owned()];
    let wire = encode_lsa(42, 1_700_000_000_000, 9, &neighbors, &routes);
    let decoded = decode_lsa(&wire).unwrap();
    assert_eq!(
        decoded,
        LsaData {
            origin: 42,
            incarnation: 1_700_000_000_000,
            seq: 9,
            neighbors,
            routes,
            endpoints: vec![],
        }
    );
    assert!(decode_lsa(&wire[..wire.len() - 1]).is_none());
}

#[test]
fn endpoint_trailer_golden_and_strict_decoding() {
    let endpoints = vec!["tcp://a:1".to_owned()];
    let legacy = encode_lsa(1, 2, 3, &[], &[]);
    assert_eq!(
        encode_lsa_with_endpoints(1, 2, 3, &[], &[], &[]),
        Some(legacy.clone())
    );
    let wire = encode_lsa_with_endpoints(1, 2, 3, &[], &[], &endpoints).unwrap();
    let mut expected = legacy.clone();
    expected.extend_from_slice(b"EP\x01\x01\x09\x00tcp://a:1");
    assert_eq!(wire, expected);
    assert_eq!(decode_lsa(&wire).unwrap().endpoints, endpoints);
    for end in legacy.len() + 1..wire.len() {
        assert!(decode_lsa(&wire[..end]).is_none());
    }
    for trailer in [
        b"junk".as_slice(),
        b"EP\x02\x01",
        b"EP\x01\x00",
        b"EP\x01\x11",
    ] {
        let mut bad = legacy.clone();
        bad.extend_from_slice(trailer);
        assert!(decode_lsa(&bad).is_none());
    }
    let mut bad = wire.clone();
    bad.push(0);
    assert!(decode_lsa(&bad).is_none());
    let mut bad = legacy;
    bad.extend_from_slice(b"EP\x01\x01\x01\x00\xff");
    assert!(decode_lsa(&bad).is_none());
}

#[test]
fn endpoint_validation_and_limits() {
    for endpoint in [
        "tcp://example.com:123",
        "tls://127.0.0.1:443",
        "ws://[::1]:8080/path",
        "wss://example.com:443/",
    ] {
        assert!(valid_mesh_endpoint(endpoint), "{endpoint}");
    }
    for endpoint in [
        "file:///tmp/x",
        "tcp://user@host:1",
        "tcp://host:0",
        "tcp://host",
        "tcp://*:1",
        "tcp://0.0.0.0:1",
        "tcp://[::]:1",
        "tcp://host:65536",
        "tcp://host:1/path",
        "ws://host:1/?x",
        "ws://host:1/#x",
        "tcp://host:1 ",
        "tcp://host:1\n",
        "tcp://[broken]:1",
        "tcp://host:1:2",
        "tcp://[::ffff:0.0.0.0]:1",
        "ws://host:1/%00",
        "ws://host:1/%xx",
    ] {
        assert!(!valid_mesh_endpoint(endpoint), "{endpoint}");
    }
    let endpoint = format!("ws://a:1/{}", "x".repeat(503));
    assert_eq!(endpoint.len(), 512);
    assert!(valid_mesh_endpoint(&endpoint));
    assert!(!valid_mesh_endpoint(&(endpoint.clone() + "x")));
    let endpoints = vec![endpoint; MAX_LSA_ENDPOINTS];
    let wire = encode_lsa_with_endpoints(0, 0, 0, &[], &[], &endpoints).unwrap();
    assert_eq!(decode_lsa(&wire).unwrap().endpoints, endpoints);
    assert!(
        encode_lsa_with_endpoints(
            0,
            0,
            0,
            &[],
            &[],
            &vec!["tcp://a:1".to_owned(); MAX_LSA_ENDPOINTS + 1]
        )
        .is_none()
    );
    assert!(encode_lsa_with_endpoints(0, 0, 0, &[], &[], &["file:///tmp/x".to_owned()]).is_none());
    let mut malformed = encode_lsa(0, 0, 0, &[], &[]);
    malformed.extend_from_slice(b"EP\x01\x01\x0d\x00file:///tmp/x");
    assert!(decode_lsa(&malformed).is_none());
}

#[test]
fn dbd_summary_round_trip() {
    let entries = vec![(0, 100, 1), (1, 100, 5), (512, 200, 99)];
    let wire = encode_dbd_summary(&entries);
    assert_eq!(decode_dbd_summary(&wire), Some(entries));
    assert!(decode_dbd_summary(&wire[..wire.len() - 1]).is_none());
}

#[test]
fn endpoint_dbd_bitmap_golden_and_legacy() {
    let entries: Vec<_> = (0..10)
        .map(|i| (i, 2, 3, i == 0 || i == 7 || i == 8))
        .collect();
    let legacy: Vec<_> = entries.iter().map(|&(o, i, s, _)| (o, i, s)).collect();
    let mut expected = encode_dbd_summary(&legacy);
    expected.extend_from_slice(b"EP\x01\x81\x01");
    assert_eq!(encode_endpoint_dbd(&entries), expected);
    assert_eq!(decode_endpoint_dbd(&expected), Some(entries));
    let plain = encode_dbd_summary(&legacy);
    let expected_plain: Vec<_> = legacy.iter().map(|&(o, i, s)| (o, i, s, false)).collect();
    assert_eq!(decode_endpoint_dbd(&plain), Some(expected_plain.clone()));
    assert_eq!(encode_endpoint_dbd(&expected_plain), plain);
}

#[test]
fn endpoint_dbd_rejects_malformed_trailers() {
    let legacy = encode_dbd_summary(&[(1, 2, 3)]);
    for trailer in [
        b"E".as_slice(),
        b"EP\x02\x01",
        b"EP\x01",
        b"EP\x01\x02",
        b"EP\x01\x01\x00",
        b"junk",
    ] {
        let mut wire = legacy.clone();
        wire.extend_from_slice(trailer);
        assert!(decode_endpoint_dbd(&wire).is_none(), "{trailer:?}");
    }
    assert!(decode_endpoint_dbd(&legacy[..legacy.len() - 1]).is_none());
}

#[test]
fn fnv1a_is_deterministic_and_distinct() {
    assert_eq!(fnv1a_64("@mesh/n-1:compute"), fnv1a_64("@mesh/n-1:compute"));
    assert_ne!(fnv1a_64("@mesh/n-1:compute"), fnv1a_64("@mesh/n-2:compute"));
}
