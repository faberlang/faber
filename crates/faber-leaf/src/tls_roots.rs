//! Common TLS client trust. Environment paths override the platform store in
//! rustls-native-certs; bundled roots remain available in either case. Unreadable sources and
//! invalid individual certificates leave the other successfully loaded roots intact.

pub(crate) fn client_roots() -> rustls::RootCertStore {
    let mut roots = rustls::RootCertStore::empty();
    roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    let native = rustls_native_certs::load_native_certs();
    roots.add_parsable_certificates(native.certs);
    roots
}
