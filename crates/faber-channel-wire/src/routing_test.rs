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

fn sample_base(endpoints: Vec<String>) -> LsaData {
    LsaData {
        origin: 7,
        incarnation: 100,
        seq: 5,
        neighbors: vec![1, 2],
        routes: vec!["@mesh/a:work".to_owned()],
        endpoints,
    }
}

#[test]
fn extended_lsa_golden_all_four_combinations_and_legacy_decode_compat() {
    let endpoints = vec!["tcp://a:1".to_owned()];
    let names = b"\x01\x02name-rec\xff".to_vec();

    let legacy_base = sample_base(vec![]);
    let ep_base = sample_base(endpoints.clone());

    let lsa_legacy = ExtendedLsaData {
        base: legacy_base.clone(),
        names_record: None,
    };
    let lsa_ep = ExtendedLsaData {
        base: ep_base.clone(),
        names_record: None,
    };
    let lsa_nm = ExtendedLsaData {
        base: legacy_base.clone(),
        names_record: Some(names.clone()),
    };
    let lsa_both = ExtendedLsaData {
        base: ep_base,
        names_record: Some(names.clone()),
    };

    let legacy_wire = encode_lsa(
        legacy_base.origin,
        legacy_base.incarnation,
        legacy_base.seq,
        &legacy_base.neighbors,
        &legacy_base.routes,
    );
    let ep_wire = encode_lsa_with_endpoints(
        legacy_base.origin,
        legacy_base.incarnation,
        legacy_base.seq,
        &legacy_base.neighbors,
        &legacy_base.routes,
        &endpoints,
    )
    .unwrap();

    let wire_legacy = encode_extended_lsa(&lsa_legacy).unwrap();
    let wire_ep = encode_extended_lsa(&lsa_ep).unwrap();
    let wire_nm = encode_extended_lsa(&lsa_nm).unwrap();
    let wire_both = encode_extended_lsa(&lsa_both).unwrap();

    // 1. Legacy byte parity
    assert_eq!(wire_legacy, legacy_wire);
    assert_eq!(decode_extended_lsa(&wire_legacy), Some(lsa_legacy.clone()));
    assert_eq!(decode_lsa(&wire_legacy), Some(legacy_base));

    // 2. Endpoints-only byte parity
    assert_eq!(wire_ep, ep_wire);
    assert_eq!(decode_extended_lsa(&wire_ep), Some(lsa_ep.clone()));
    assert_eq!(decode_lsa(&wire_ep), Some(lsa_ep.base.clone()));

    // 3. Names-only golden bytes
    let mut expected_nm = legacy_wire.clone();
    expected_nm.extend_from_slice(b"NM\x01\x0b\x00\x01\x02name-rec\xff");
    assert_eq!(wire_nm, expected_nm);
    assert_eq!(decode_extended_lsa(&wire_nm), Some(lsa_nm));
    assert!(decode_lsa(&wire_nm).is_none());

    // 4. Endpoints + names golden bytes
    let mut expected_both = ep_wire.clone();
    expected_both.extend_from_slice(b"NM\x01\x0b\x00\x01\x02name-rec\xff");
    assert_eq!(wire_both, expected_both);
    assert_eq!(decode_extended_lsa(&wire_both), Some(lsa_both.clone()));
    assert!(decode_lsa(&wire_both).is_none());

    // Capability projections match all 4 combinations and legacy decode_lsa behavior
    assert_eq!(
        project_extended_lsa(&lsa_both, false, false),
        Some(wire_legacy)
    );
    assert_eq!(project_extended_lsa(&lsa_both, true, false), Some(wire_ep));
    assert_eq!(project_extended_lsa(&lsa_both, false, true), Some(wire_nm));
    assert_eq!(project_extended_lsa(&lsa_both, true, true), Some(wire_both));

    assert!(decode_lsa(&project_extended_lsa(&lsa_both, false, false).unwrap()).is_some());
    assert!(decode_lsa(&project_extended_lsa(&lsa_both, true, false).unwrap()).is_some());
    assert!(decode_lsa(&project_extended_lsa(&lsa_both, false, true).unwrap()).is_none());
    assert!(decode_lsa(&project_extended_lsa(&lsa_both, true, true).unwrap()).is_none());
}

#[test]
fn extended_lsa_limits_and_strict_decoding() {
    let legacy = encode_lsa(1, 2, 3, &[], &[]);
    let base = LsaData {
        origin: 1,
        incarnation: 2,
        seq: 3,
        neighbors: vec![],
        routes: vec![],
        endpoints: vec![],
    };

    // Empty names record rejected by encoder and decoder
    assert!(
        encode_extended_lsa(&ExtendedLsaData {
            base: base.clone(),
            names_record: Some(vec![]),
        })
        .is_none()
    );
    let mut zero_len = legacy.clone();
    zero_len.extend_from_slice(b"NM\x01\x00\x00");
    assert!(decode_extended_lsa(&zero_len).is_none());

    // Exact max 4096 accepted; 4097 rejected by encoder and decoder
    let max_record = vec![0xab; MAX_LSA_NAMES_RECORD];
    let max_lsa = ExtendedLsaData {
        base: base.clone(),
        names_record: Some(max_record),
    };
    let max_wire = encode_extended_lsa(&max_lsa).unwrap();
    assert_eq!(decode_extended_lsa(&max_wire), Some(max_lsa));

    assert!(
        encode_extended_lsa(&ExtendedLsaData {
            base: base.clone(),
            names_record: Some(vec![0xab; MAX_LSA_NAMES_RECORD + 1]),
        })
        .is_none()
    );
    let mut too_long = legacy.clone();
    too_long.extend_from_slice(b"NM\x01");
    too_long.extend_from_slice(&(u16::try_from(MAX_LSA_NAMES_RECORD + 1).unwrap()).to_le_bytes());
    too_long.resize(too_long.len() + MAX_LSA_NAMES_RECORD + 1, 0xab);
    assert!(decode_extended_lsa(&too_long).is_none());

    // Every truncation offset on endpoints+names fails
    let full = ExtendedLsaData {
        base: LsaData {
            endpoints: vec!["tcp://a:1".to_owned()],
            ..base
        },
        names_record: Some(b"node-1".to_vec()),
    };
    let full_wire = encode_extended_lsa(&full).unwrap();
    for end in 0..full_wire.len() {
        let is_valid_prefix = end == legacy.len()
            || end
                == encode_lsa_with_endpoints(1, 2, 3, &[], &[], &full.base.endpoints)
                    .unwrap()
                    .len();
        assert_eq!(
            decode_extended_lsa(&full_wire[..end]).is_some(),
            is_valid_prefix,
            "truncation offset {end}"
        );
    }

    // Trailing garbage after NM
    let mut trailing = full_wire;
    trailing.push(0);
    assert!(decode_extended_lsa(&trailing).is_none());

    let ep_trailer = b"EP\x01\x01\x09\x00tcp://a:1";
    let nm_trailer = b"NM\x01\x03\x00abc";

    // Duplicate EP, duplicate NM, NM before EP, unknown versions
    let mut dup_ep = legacy.clone();
    dup_ep.extend_from_slice(ep_trailer);
    dup_ep.extend_from_slice(ep_trailer);
    assert!(decode_extended_lsa(&dup_ep).is_none());

    let mut dup_nm = legacy.clone();
    dup_nm.extend_from_slice(nm_trailer);
    dup_nm.extend_from_slice(nm_trailer);
    assert!(decode_extended_lsa(&dup_nm).is_none());

    let mut nm_before_ep = legacy.clone();
    nm_before_ep.extend_from_slice(nm_trailer);
    nm_before_ep.extend_from_slice(ep_trailer);
    assert!(decode_extended_lsa(&nm_before_ep).is_none());

    for bad_trailer in [
        b"EP\x02\x01\x09\x00tcp://a:1".as_slice(),
        b"NM\x02\x03\x00abc".as_slice(),
        b"XX\x01\x01\x00a".as_slice(),
        b"EP\x01\x01\x0d\x00file:///tmp/x".as_slice(),
    ] {
        let mut bad = legacy.clone();
        bad.extend_from_slice(bad_trailer);
        assert!(decode_extended_lsa(&bad).is_none(), "{bad_trailer:?}");
    }
}

#[test]
fn merge_extended_lsa_orders_conflicts_and_versions() {
    let ep1 = vec!["tcp://a:1".to_owned()];
    let ep2 = vec!["tcp://b:2".to_owned()];
    let nm1 = b"record-1".to_vec();
    let nm2 = b"record-2".to_vec();

    let lsa_plain = ExtendedLsaData {
        base: sample_base(vec![]),
        names_record: None,
    };
    let lsa_ep = ExtendedLsaData {
        base: sample_base(ep1.clone()),
        names_record: None,
    };
    let lsa_nm = ExtendedLsaData {
        base: sample_base(vec![]),
        names_record: Some(nm1.clone()),
    };
    let lsa_both = ExtendedLsaData {
        base: sample_base(ep1),
        names_record: Some(nm1),
    };

    // Equal version enrichment in every arrival order
    assert_eq!(merge_extended_lsa(&lsa_ep, &lsa_nm), Some(lsa_both.clone()));
    assert_eq!(merge_extended_lsa(&lsa_nm, &lsa_ep), Some(lsa_both.clone()));
    assert_eq!(
        merge_extended_lsa(&lsa_plain, &lsa_both),
        Some(lsa_both.clone())
    );

    let step1 = merge_extended_lsa(&lsa_plain, &lsa_ep).unwrap();
    assert_eq!(step1, lsa_ep);
    assert_eq!(merge_extended_lsa(&step1, &lsa_nm), Some(lsa_both.clone()));

    // Missing fields on legacy/partial projection never withdraw existing fields
    assert_eq!(merge_extended_lsa(&lsa_both, &lsa_plain), None);
    assert_eq!(merge_extended_lsa(&lsa_both, &lsa_ep), None);
    assert_eq!(merge_extended_lsa(&lsa_both, &lsa_nm), None);
    assert!(!should_accept_extended_lsa(&lsa_both, &lsa_plain));

    // Identical re-arrival returns None
    assert_eq!(merge_extended_lsa(&lsa_plain, &lsa_plain), None);
    assert_eq!(merge_extended_lsa(&lsa_ep, &lsa_ep), None);
    assert_eq!(merge_extended_lsa(&lsa_nm, &lsa_nm), None);
    assert_eq!(merge_extended_lsa(&lsa_both, &lsa_both), None);

    // Same-version conflicts rejected
    let diff_nbrs = ExtendedLsaData {
        base: LsaData {
            neighbors: vec![1, 3],
            ..lsa_both.base.clone()
        },
        names_record: lsa_both.names_record.clone(),
    };
    let diff_routes = ExtendedLsaData {
        base: LsaData {
            routes: vec!["@mesh/b:work".to_owned()],
            ..lsa_both.base.clone()
        },
        names_record: lsa_both.names_record.clone(),
    };
    let diff_ep = ExtendedLsaData {
        base: LsaData {
            endpoints: ep2,
            ..lsa_both.base.clone()
        },
        names_record: lsa_both.names_record.clone(),
    };
    let diff_nm = ExtendedLsaData {
        base: lsa_both.base.clone(),
        names_record: Some(nm2),
    };
    assert_eq!(merge_extended_lsa(&lsa_both, &diff_nbrs), None);
    assert_eq!(merge_extended_lsa(&lsa_both, &diff_routes), None);
    assert_eq!(merge_extended_lsa(&lsa_both, &diff_ep), None);
    assert_eq!(merge_extended_lsa(&lsa_both, &diff_nm), None);

    // Newer version with empty endpoints and None names replaces cleanly without inheriting stale data
    let newer_seq_empty = ExtendedLsaData {
        base: LsaData {
            seq: lsa_both.base.seq + 1,
            endpoints: vec![],
            ..lsa_both.base.clone()
        },
        names_record: None,
    };
    assert_eq!(
        merge_extended_lsa(&lsa_both, &newer_seq_empty),
        Some(newer_seq_empty.clone())
    );
    assert!(should_accept_extended_lsa(&lsa_both, &newer_seq_empty));

    let newer_inc_empty = ExtendedLsaData {
        base: LsaData {
            incarnation: lsa_both.base.incarnation + 1,
            seq: 1,
            endpoints: vec![],
            ..lsa_both.base.clone()
        },
        names_record: None,
    };
    assert_eq!(
        merge_extended_lsa(&lsa_both, &newer_inc_empty),
        Some(newer_inc_empty)
    );

    // Older version rejected
    let older_seq = ExtendedLsaData {
        base: LsaData {
            seq: lsa_both.base.seq - 1,
            ..lsa_both.base.clone()
        },
        names_record: Some(b"newer-bytes".to_vec()),
    };
    let older_inc = ExtendedLsaData {
        base: LsaData {
            incarnation: lsa_both.base.incarnation - 1,
            seq: 999,
            ..lsa_both.base.clone()
        },
        names_record: Some(b"newer-bytes".to_vec()),
    };
    assert_eq!(merge_extended_lsa(&lsa_both, &older_seq), None);
    assert_eq!(merge_extended_lsa(&lsa_both, &older_inc), None);

    // Mismatched origin rejected even if newer
    let wrong_origin = ExtendedLsaData {
        base: LsaData {
            origin: lsa_both.base.origin + 1,
            incarnation: lsa_both.base.incarnation + 1,
            ..lsa_both.base.clone()
        },
        names_record: lsa_both.names_record.clone(),
    };
    assert_eq!(merge_extended_lsa(&lsa_both, &wrong_origin), None);
}

#[test]
fn extended_dbd_golden_parity_projections_and_strict_decoding() {
    let entries: Vec<_> = (0u16..10)
        .map(|i| ExtendedDbdEntry {
            origin: i,
            incarnation: 2,
            seq: 3,
            has_endpoints: i == 0 || i == 7 || i == 8,
            has_names: i == 1 || i == 7 || i == 9,
        })
        .collect();
    let legacy_summary: Vec<_> = entries
        .iter()
        .map(|e| (e.origin, e.incarnation, e.seq))
        .collect();
    let legacy_ep: Vec<_> = entries
        .iter()
        .map(|e| (e.origin, e.incarnation, e.seq, e.has_endpoints))
        .collect();

    let plain_wire = encode_dbd_summary(&legacy_summary);
    let ep_wire = encode_endpoint_dbd(&legacy_ep);

    let mut expected_nm = plain_wire.clone();
    expected_nm.extend_from_slice(b"NM\x01\x82\x02");

    let mut expected_both = ep_wire.clone();
    expected_both.extend_from_slice(b"NM\x01\x82\x02");

    assert_eq!(encode_extended_dbd(&entries), expected_both);
    assert_eq!(decode_extended_dbd(&expected_both), Some(entries.clone()));

    // Projections and parity
    assert_eq!(project_extended_dbd(&entries, false, false), plain_wire);
    assert_eq!(project_extended_dbd(&entries, true, false), ep_wire);
    assert_eq!(project_extended_dbd(&entries, false, true), expected_nm);
    assert_eq!(project_extended_dbd(&entries, true, true), expected_both);

    assert_eq!(
        decode_extended_dbd(&plain_wire),
        Some(
            entries
                .iter()
                .map(|e| ExtendedDbdEntry {
                    has_endpoints: false,
                    has_names: false,
                    ..*e
                })
                .collect()
        )
    );
    assert_eq!(
        decode_extended_dbd(&ep_wire),
        Some(
            entries
                .iter()
                .map(|e| ExtendedDbdEntry {
                    has_names: false,
                    ..*e
                })
                .collect()
        )
    );
    assert_eq!(
        decode_extended_dbd(&expected_nm),
        Some(
            entries
                .iter()
                .map(|e| ExtendedDbdEntry {
                    has_endpoints: false,
                    ..*e
                })
                .collect()
        )
    );

    // Empty DBD round-trip vs empty count with trailing header
    assert_eq!(encode_extended_dbd(&[]), vec![0, 0]);
    assert_eq!(decode_extended_dbd(&[0, 0]), Some(vec![]));
    for bad_empty in [b"\x00\x00EP\x01".as_slice(), b"\x00\x00NM\x01".as_slice()] {
        assert!(decode_extended_dbd(bad_empty).is_none());
    }

    // Malformed trailers for 1-entry summary
    let one_legacy = encode_dbd_summary(&[(1, 2, 3)]);
    assert!(decode_extended_dbd(&one_legacy[..one_legacy.len() - 1]).is_none());
    for trailer in [
        b"E".as_slice(),
        b"EP\x02\x01",
        b"NM\x02\x01",
        b"EP\x01",
        b"NM\x01",
        b"EP\x01\x02",
        b"NM\x01\x02",
        b"EP\x01\x01\x00",
        b"NM\x01\x01\x00",
        b"EP\x01\x01EP\x01\x01",
        b"NM\x01\x01NM\x01\x01",
        b"NM\x01\x01EP\x01\x01",
        b"EP\x01\x01NM\x01\x01junk",
        b"junk",
    ] {
        let mut bad = one_legacy.clone();
        bad.extend_from_slice(trailer);
        assert!(decode_extended_dbd(&bad).is_none(), "{trailer:?}");
    }
}

#[test]
fn peer_needs_extended_lsa_matrix() {
    let local_both = ExtendedLsaData {
        base: sample_base(vec!["tcp://a:1".to_owned()]),
        names_record: Some(b"rec".to_vec()),
    };
    let local_plain = ExtendedLsaData {
        base: sample_base(vec![]),
        names_record: None,
    };

    // Missing entry always needed
    assert!(peer_needs_extended_lsa(&local_plain, None, false, false));

    // Newer local always needed regardless of capabilities
    let older_remote = Some(ExtendedDbdEntry {
        origin: 7,
        incarnation: 100,
        seq: 4,
        has_endpoints: true,
        has_names: true,
    });
    assert!(peer_needs_extended_lsa(
        &local_plain,
        older_remote,
        false,
        false
    ));

    // Older local never needed
    let newer_remote = Some(ExtendedDbdEntry {
        origin: 7,
        incarnation: 100,
        seq: 6,
        has_endpoints: false,
        has_names: false,
    });
    assert!(!peer_needs_extended_lsa(
        &local_both,
        newer_remote,
        true,
        true
    ));

    // Equal version depends on peer capabilities and missing flags
    let remote_none = Some(ExtendedDbdEntry {
        origin: 7,
        incarnation: 100,
        seq: 5,
        has_endpoints: false,
        has_names: false,
    });
    assert!(!peer_needs_extended_lsa(
        &local_both,
        remote_none,
        false,
        false
    ));
    assert!(peer_needs_extended_lsa(
        &local_both,
        remote_none,
        true,
        false
    ));
    assert!(peer_needs_extended_lsa(
        &local_both,
        remote_none,
        false,
        true
    ));
    assert!(peer_needs_extended_lsa(
        &local_both,
        remote_none,
        true,
        true
    ));
    assert!(!peer_needs_extended_lsa(
        &local_plain,
        remote_none,
        true,
        true
    ));

    let remote_ep = Some(ExtendedDbdEntry {
        origin: 7,
        incarnation: 100,
        seq: 5,
        has_endpoints: true,
        has_names: false,
    });
    assert!(!peer_needs_extended_lsa(
        &local_both,
        remote_ep,
        true,
        false
    ));
    assert!(peer_needs_extended_lsa(&local_both, remote_ep, true, true));

    let remote_nm = Some(ExtendedDbdEntry {
        origin: 7,
        incarnation: 100,
        seq: 5,
        has_endpoints: false,
        has_names: true,
    });
    assert!(!peer_needs_extended_lsa(
        &local_both,
        remote_nm,
        false,
        true
    ));
    assert!(peer_needs_extended_lsa(&local_both, remote_nm, true, true));

    let remote_both = Some(ExtendedDbdEntry {
        origin: 7,
        incarnation: 100,
        seq: 5,
        has_endpoints: true,
        has_names: true,
    });
    assert!(!peer_needs_extended_lsa(
        &local_both,
        remote_both,
        true,
        true
    ));
}
