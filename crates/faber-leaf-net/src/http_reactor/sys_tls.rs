//! Non-blocking `rustls` TLS 1.3 configuration builders and sans-I/O stream wrapper.

use rustls::{ClientConfig, ServerConfig};
use std::io;
use std::sync::Arc;

/// Progress summary returned by [`AsyncTlsStream::drive_read`] and [`AsyncTlsStream::drive_write`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct IoStep {
    /// Plaintext bytes transferred during this step.
    pub bytes: usize,
    /// Peer performed an orderly EOF / TLS `close_notify`.
    pub eof: bool,
    /// `rustls` still has outbound ciphertext waiting to be flushed.
    pub want_write: bool,
    /// Underlying socket returned `WouldBlock` before finishing the step.
    pub would_block: bool,
}

/// Build a TLS 1.3 server configuration accepting either PEM text or filesystem paths.
///
/// When `ca_pem` is supplied, mutual TLS (mTLS) client certificate verification is required.
pub(crate) fn build_http_server_tls(
    cert_pem: &str,
    key_pem: &str,
    ca_pem: Option<&str>,
) -> io::Result<Arc<ServerConfig>> {
    let provider = ring_provider();
    let certs = load_cert_chain(cert_pem, "cert")?;
    let key = load_private_key(key_pem)?;
    let builder = ServerConfig::builder_with_provider(Arc::clone(&provider))
        .with_protocol_versions(&[&rustls::version::TLS13, &rustls::version::TLS12])
        .map_err(|err| io::Error::other(format!("tls server protocol: {err}")))?;
    let mut config = if let Some(ca_src) = ca_pem {
        let roots = load_root_store(ca_src)?;
        let verifier =
            rustls::server::WebPkiClientVerifier::builder_with_provider(Arc::new(roots), provider)
                .build()
                .map_err(|err| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("tls client verifier: {err}"),
                    )
                })?;
        builder
            .with_client_cert_verifier(verifier)
            .with_single_cert(certs, key)
            .map_err(|err| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("tls server cert: {err}"),
                )
            })?
    } else {
        builder
            .with_no_client_auth()
            .with_single_cert(certs, key)
            .map_err(|err| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("tls server cert: {err}"),
                )
            })?
    };
    config.send_tls13_tickets = 0;
    Ok(Arc::new(config))
}

/// Build a TLS 1.3 client configuration accepting an optional custom CA (PEM text or path).
pub(crate) fn build_http_client_tls(ca_pem: Option<&str>) -> io::Result<Arc<ClientConfig>> {
    let provider = ring_provider();
    let roots = match ca_pem {
        Some(ca_src) => load_root_store(ca_src)?,
        None => crate::tls_roots::client_roots(),
    };
    let config = ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13, &rustls::version::TLS12])
        .map_err(|err| io::Error::other(format!("tls client protocol: {err}")))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    Ok(Arc::new(config))
}

fn ring_provider() -> Arc<rustls::crypto::CryptoProvider> {
    // WHY: `faber-leaf` enables only rustls's `ring` provider (no aws-lc-rs dependency).
    #[allow(deprecated)]
    let provider = rustls::crypto::ring::default_provider();
    drop(provider.clone().install_default());
    Arc::new(provider)
}

fn load_pem_bytes(source: &str) -> io::Result<Vec<u8>> {
    if source.trim_start().starts_with("-----BEGIN ") {
        Ok(source.as_bytes().to_vec())
    } else {
        std::fs::read(source)
    }
}

fn load_cert_chain(
    source: &str,
    label: &str,
) -> io::Result<Vec<rustls::pki_types::CertificateDer<'static>>> {
    let bytes = load_pem_bytes(source)?;
    let certs = rustls_pemfile::certs(&mut bytes.as_slice())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|err| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("tls {label} pem: {err}"),
            )
        })?;
    if certs.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("tls {label} contains no certificates"),
        ));
    }
    Ok(certs)
}

fn load_private_key(source: &str) -> io::Result<rustls::pki_types::PrivateKeyDer<'static>> {
    let bytes = load_pem_bytes(source)?;
    rustls_pemfile::private_key(&mut bytes.as_slice())
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, format!("tls key pem: {err}")))?
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "tls key contains no private key",
            )
        })
}

fn load_root_store(ca_source: &str) -> io::Result<rustls::RootCertStore> {
    let certs = load_cert_chain(ca_source, "ca")?;
    let mut roots = rustls::RootCertStore::empty();
    for cert in certs {
        roots.add(cert).map_err(|err| {
            io::Error::new(io::ErrorKind::InvalidInput, format!("tls ca cert: {err}"))
        })?;
    }
    Ok(roots)
}

#[cfg(unix)]
mod unix_tls {
    use super::IoStep;
    use crate::http_reactor::slab::ByteQueue;
    use rustls::pki_types::ServerName;
    use rustls::{ClientConfig, ClientConnection, Connection, ServerConfig, ServerConnection};
    use std::io::{self, Read, Write};
    use std::os::unix::io::RawFd;
    use std::sync::Arc;

    /// Maximum consecutive zero-plaintext TLS records allowed during one read pass.
    const MAX_IDLE_TLS_RECORDS: u32 = 64;

    /// Non-owning `Read`/`Write` adapter over a non-blocking Unix socket descriptor.
    struct FdIo(RawFd);

    impl Read for FdIo {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            // SAFETY: `buf` is valid writable memory of `buf.len()` bytes.
            let n = unsafe { libc::read(self.0, buf.as_mut_ptr().cast(), buf.len()) };
            if n < 0 {
                Err(io::Error::last_os_error())
            } else {
                usize::try_from(n).map_err(|_| io::Error::other("negative read count"))
            }
        }
    }

    impl Write for FdIo {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            // SAFETY: `buf` is valid readable memory of `buf.len()` bytes.
            let n = unsafe { libc::write(self.0, buf.as_ptr().cast(), buf.len()) };
            if n < 0 {
                Err(io::Error::last_os_error())
            } else {
                usize::try_from(n).map_err(|_| io::Error::other("negative write count"))
            }
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    /// Non-blocking sans-I/O `rustls` TLS 1.3 stream operating over a caller-owned `RawFd`.
    ///
    /// Does not close `fd` on drop; the caller owns descriptor lifetime.
    pub(crate) struct AsyncTlsStream {
        io: FdIo,
        conn: Connection,
        peer_eof: bool,
    }

    impl AsyncTlsStream {
        /// Wrap an accepted non-blocking descriptor as a TLS 1.3 server stream.
        pub(crate) fn new_server(fd: RawFd, config: Arc<ServerConfig>) -> io::Result<Self> {
            let server = ServerConnection::new(config)
                .map_err(|err| io::Error::other(format!("tls server init: {err}")))?;
            Ok(Self {
                io: FdIo(fd),
                conn: Connection::Server(server),
                peer_eof: false,
            })
        }

        /// Wrap a connected non-blocking descriptor as a TLS 1.3 client stream.
        pub(crate) fn new_client(
            fd: RawFd,
            config: Arc<ClientConfig>,
            server_name: &str,
        ) -> io::Result<Self> {
            let bare = server_name.trim_start_matches('[').trim_end_matches(']');
            let name = ServerName::try_from(bare.to_owned()).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("invalid TLS server name: {server_name}"),
                )
            })?;
            let client = ClientConnection::new(config, name)
                .map_err(|err| io::Error::other(format!("tls client init: {err}")))?;
            Ok(Self {
                io: FdIo(fd),
                conn: Connection::Client(client),
                peer_eof: false,
            })
        }

        /// Borrow the underlying raw file descriptor.
        pub(crate) const fn as_raw_fd(&self) -> RawFd {
            self.io.0
        }

        /// Whether the TLS handshake is still in progress.
        pub(crate) fn is_handshaking(&self) -> bool {
            self.conn.is_handshaking()
        }

        /// Whether `rustls` has outbound ciphertext ready to write.
        pub(crate) fn wants_write(&self) -> bool {
            self.conn.wants_write()
        }

        /// Drive inbound TLS decryption and append up to `max_bytes` of plaintext into `out`.
        pub(crate) fn drive_read(
            &mut self,
            out: &mut Vec<u8>,
            max_bytes: usize,
        ) -> io::Result<IoStep> {
            let mut step = IoStep::default();
            let mut empty_records = 0u32;
            let mut scratch = [0u8; 8192];

            step.would_block |= self.flush_tls()?;

            while step.bytes < max_bytes {
                if !self.conn.is_handshaking() {
                    let want = (max_bytes - step.bytes).min(scratch.len());
                    match self.conn.reader().read(&mut scratch[..want]) {
                        Ok(0) => {
                            step.eof = true;
                            break;
                        }
                        Ok(n) => {
                            out.extend_from_slice(&scratch[..n]);
                            step.bytes += n;
                            continue;
                        }
                        Err(err) if err.kind() == io::ErrorKind::WouldBlock => {}
                        Err(err) => return Err(err),
                    }
                }
                if self.peer_eof {
                    if self.conn.is_handshaking() {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "peer closed during tls handshake",
                        ));
                    }
                    step.eof = true;
                    break;
                }
                match self.conn.read_tls(&mut self.io) {
                    Ok(0) => {
                        self.peer_eof = true;
                        if let Err(err) = self.conn.process_new_packets() {
                            drop(self.flush_tls());
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!("tls read: {err}"),
                            ));
                        }
                        if self.conn.is_handshaking() {
                            return Err(io::Error::new(
                                io::ErrorKind::UnexpectedEof,
                                "peer closed during tls handshake",
                            ));
                        }
                    }
                    Ok(_) => {
                        let io_state = match self.conn.process_new_packets() {
                            Ok(s) => s,
                            Err(err) => {
                                drop(self.flush_tls());
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    format!("tls read: {err}"),
                                ));
                            }
                        };
                        step.would_block |= self.flush_tls()?;
                        if io_state.plaintext_bytes_to_read() == 0 {
                            empty_records = empty_records.saturating_add(1);
                            if empty_records > MAX_IDLE_TLS_RECORDS {
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    "too many zero-plaintext tls records",
                                ));
                            }
                        } else {
                            empty_records = 0;
                        }
                    }
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                        step.would_block = true;
                        break;
                    }
                    Err(err) => return Err(err),
                }
            }
            step.want_write = self.conn.wants_write();
            Ok(step)
        }

        /// Encrypt queued plaintext from `queue` and flush TLS ciphertext to the socket.
        pub(crate) fn drive_write(&mut self, queue: &mut ByteQueue) -> io::Result<IoStep> {
            let mut step = IoStep::default();
            step.would_block |= self.flush_tls()?;
            if !self.conn.is_handshaking() && !self.conn.wants_write() && !queue.is_empty() {
                while !queue.is_empty() && !self.conn.wants_write() {
                    let src = queue.readable();
                    let n = self.conn.writer().write(src)?;
                    if n == 0 {
                        break;
                    }
                    queue.consume(n);
                    step.bytes += n;
                    let wb = self.flush_tls()?;
                    step.would_block |= wb;
                    if wb {
                        break;
                    }
                }
            }
            step.want_write = self.conn.wants_write();
            Ok(step)
        }

        /// Queue a TLS `close_notify` alert and attempt to flush it immediately.
        pub(crate) fn send_close_notify(&mut self) {
            self.conn.send_close_notify();
            drop(self.flush_tls());
        }

        /// Unwrap a server TLS stream into its raw descriptor and `rustls::ServerConnection`.
        pub(crate) fn into_server_connection(self) -> Option<(RawFd, ServerConnection)> {
            match self.conn {
                Connection::Server(server) => Some((self.io.0, server)),
                Connection::Client(_) => None,
            }
        }

        fn flush_tls(&mut self) -> io::Result<bool> {
            while self.conn.wants_write() {
                match self.conn.write_tls(&mut self.io) {
                    Ok(0) => {
                        return Err(io::Error::new(
                            io::ErrorKind::WriteZero,
                            "tls socket closed during write",
                        ));
                    }
                    Ok(_) => {}
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => return Ok(true),
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                    Err(err) => return Err(err),
                }
            }
            Ok(false)
        }
    }
}

#[cfg(unix)]
pub(crate) use unix_tls::AsyncTlsStream;
