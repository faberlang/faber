//! Off-reactor DNS resolution so hostname lookups never block the `kqueue`/`epoll`
//! HTTP client event loop. Numeric IPv4/IPv6 literals resolve inline with zero
//! thread handoff.

#[cfg(unix)]
mod unix_dns {
    use crate::reactor_wake::signal_wake_fd;
    use std::io;
    use std::net::{IpAddr, SocketAddr, ToSocketAddrs};
    use std::os::unix::io::RawFd;
    use std::sync::mpsc::{self, Receiver, Sender};
    use std::thread::{self, JoinHandle};

    #[cfg(test)]
    pub(crate) type LookupFn =
        std::sync::Arc<dyn Fn(&str, u16) -> io::Result<Vec<SocketAddr>> + Send + Sync>;

    /// One DNS lookup request dispatched to the background worker thread.
    pub(crate) struct DnsQuery {
        pub token: u64,
        pub host: String,
        pub port: u16,
    }

    /// Completed DNS lookup result returned to the reactor thread.
    pub(crate) struct DnsResult {
        pub token: u64,
        pub result: io::Result<Vec<SocketAddr>>,
    }

    /// Parse a numeric IPv4 or IPv6 literal (with optional `[...]` brackets) inline.
    pub(crate) fn parse_numeric_addr(host: &str, port: u16) -> Option<SocketAddr> {
        let bare = host.trim_start_matches('[').trim_end_matches(']');
        bare.parse::<IpAddr>()
            .ok()
            .map(|ip| SocketAddr::new(ip, port))
    }

    /// Dedicated background DNS lookup worker that wakes the reactor pipe on completion.
    pub(crate) struct DnsResolver {
        query_tx: Option<Sender<DnsQuery>>,
        result_rx: Receiver<DnsResult>,
        worker: Option<JoinHandle<()>>,
    }

    impl DnsResolver {
        /// Spawn a DNS lookup worker thread wired to `wake_write_fd`.
        pub(crate) fn new(wake_write_fd: RawFd) -> io::Result<Self> {
            Self::spawn_worker(wake_write_fd, resolve_host)
        }

        /// Spawn a DNS worker backed by a caller-supplied deterministic lookup function.
        #[cfg(test)]
        pub(crate) fn with_lookup(wake_write_fd: RawFd, lookup: LookupFn) -> io::Result<Self> {
            Self::spawn_worker(wake_write_fd, move |host, port| lookup(host, port))
        }

        fn spawn_worker<F>(wake_write_fd: RawFd, lookup: F) -> io::Result<Self>
        where
            F: Fn(&str, u16) -> io::Result<Vec<SocketAddr>> + Send + 'static,
        {
            let (query_tx, query_rx) = mpsc::channel::<DnsQuery>();
            let (result_tx, result_rx) = mpsc::channel::<DnsResult>();
            let worker = thread::Builder::new()
                .name("faber-http-dns".to_owned())
                .spawn(move || {
                    while let Ok(query) = query_rx.recv() {
                        let resolved = lookup(&query.host, query.port);
                        if result_tx
                            .send(DnsResult {
                                token: query.token,
                                result: resolved,
                            })
                            .is_err()
                        {
                            break;
                        }
                        signal_wake_fd(wake_write_fd);
                    }
                })?;
            Ok(Self {
                query_tx: Some(query_tx),
                result_rx,
                worker: Some(worker),
            })
        }

        /// Enqueue a hostname lookup for asynchronous resolution.
        pub(crate) fn submit(&self, token: u64, host: String, port: u16) -> io::Result<()> {
            let Some(tx) = &self.query_tx else {
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "DNS resolver is closed",
                ));
            };
            tx.send(DnsQuery { token, host, port })
                .map_err(|_| io::Error::new(io::ErrorKind::BrokenPipe, "DNS worker stopped"))
        }

        /// Drain all completed DNS results currently ready.
        pub(crate) fn drain_results(&self, out: &mut Vec<DnsResult>) {
            while let Ok(item) = self.result_rx.try_recv() {
                out.push(item);
            }
        }
    }

    impl Drop for DnsResolver {
        fn drop(&mut self) {
            self.query_tx.take();
            if let Some(handle) = self.worker.take() {
                drop(handle.join());
            }
        }
    }

    fn resolve_host(host: &str, port: u16) -> io::Result<Vec<SocketAddr>> {
        let bare = host.trim_start_matches('[').trim_end_matches(']');
        if let Ok(ip) = bare.parse::<IpAddr>() {
            return Ok(vec![SocketAddr::new(ip, port)]);
        }
        let addrs: Vec<SocketAddr> = (bare, port).to_socket_addrs()?.collect();
        if addrs.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::AddrNotAvailable,
                format!("could not resolve host `{host}`"),
            ));
        }
        Ok(addrs)
    }
}

#[cfg(all(test, unix))]
pub(crate) use unix_dns::LookupFn;
#[cfg(unix)]
pub(crate) use unix_dns::{DnsResolver, DnsResult, parse_numeric_addr};
