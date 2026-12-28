use super::*;

#[test]
fn worked_message_vectors() {
    let mut claims = SignerClaims {
        key: "faberlang-release-2026-12",
        role: "publisher",
        release: Some("1.37.0"),
        created: "2026-12-13T17:00:00Z",
    };
    let digest = "429d11a1bbcf06923cde1e5186467c4da161898a5e65cf6429aa59bd02243cff";
    let message = canonical_signing_message("ed25519", "sha256", digest, &claims).unwrap();
    assert_eq!(message.len(), 234);
    assert_eq!(
        handroll::sha256::sha256_hex(&message),
        "11aa72e0ce98d320b048662b46191193a16b209207ffc3b4d61c5d35dbb70b53"
    );
    claims.release = None;
    let message = canonical_signing_message("ed25519", "sha256", digest, &claims).unwrap();
    assert_eq!(message.len(), 213);
    assert_eq!(
        handroll::sha256::sha256_hex(&message),
        "b47de83718918042dc887e7f4ee5f97c4c50bdf7a42a5255ad738e1f7df50242"
    );
}
