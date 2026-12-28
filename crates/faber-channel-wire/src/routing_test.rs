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
        }
    );
    assert!(decode_lsa(&wire[..wire.len() - 1]).is_none());
}

#[test]
fn dbd_summary_round_trip() {
    let entries = vec![(0, 100, 1), (1, 100, 5), (512, 200, 99)];
    let wire = encode_dbd_summary(&entries);
    assert_eq!(decode_dbd_summary(&wire), Some(entries));
    assert!(decode_dbd_summary(&wire[..wire.len() - 1]).is_none());
}

#[test]
fn fnv1a_is_deterministic_and_distinct() {
    assert_eq!(fnv1a_64("@mesh/n-1:compute"), fnv1a_64("@mesh/n-1:compute"));
    assert_ne!(fnv1a_64("@mesh/n-1:compute"), fnv1a_64("@mesh/n-2:compute"));
}
