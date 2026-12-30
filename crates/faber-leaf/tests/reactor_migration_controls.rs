//! Reproducible small cross-revision controls for reactor parity, sparse scheduling cost,
//! timer behavior, teardown, and resource limits (issue #3963).
//!
//! Uses only public `faber_leaf::serve` routes so the exact same test file compiles and runs
//! unchanged across baseline `b9e5cdb08577835bf5c69f067752ad7f088e1805`, `#3940`
//! (`9f83256f8482905389a11ed0d21f3690d3e18114`), and the merged candidate.
//!
//! Every test emits one structured `CONTROL_METRIC ...` line to stderr containing outcomes,
//! error classifications, teardown counters, CPU time, peak/current RSS, live descriptors,
//! OS thread counts, and latency percentiles (p50/p95/p99/max).
#![cfg(unix)]

use faber_leaf::{Arg, LeafError, Reply, serve};
use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::net::{Shutdown, TcpStream};
use std::os::unix::io::AsRawFd;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};
use tempfile::TempDir;

// Process-global leaves (notably the singleton `channel:*` EventInbox and the
// `processus:pool_*` table) are shared across tests in one binary. Serialize
// test entry points so default `cargo test` parallelism cannot steal events or
// reset sibling state; spawned worker threads never acquire this guard.
static CONTROL_LOCK: Mutex<()> = Mutex::new(());

fn lock_control() -> MutexGuard<'static, ()> {
    CONTROL_LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

// ---------------------------------------------------------------------------
// Telemetry helpers (Unix / macOS + Linux)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct ResourceSnapshot {
    cpu_us: u64,
    max_rss_kib: u64,
    fds: usize,
    threads: Option<usize>,
}

fn process_cpu_us() -> u64 {
    // SAFETY: `rusage` is a plain C struct valid when zeroed.
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: `ru` points to valid writable storage for `getrusage`.
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, &raw mut ru) };
    if rc != 0 {
        return 0;
    }
    let to_us = |tv: libc::timeval| -> u64 {
        let secs = u64::try_from(tv.tv_sec.max(0)).unwrap_or(0);
        let usecs = u64::try_from(tv.tv_usec.max(0)).unwrap_or(0);
        secs.saturating_mul(1_000_000).saturating_add(usecs)
    };
    to_us(ru.ru_utime).saturating_add(to_us(ru.ru_stime))
}

fn process_max_rss_kib() -> u64 {
    // SAFETY: `rusage` is a plain C struct valid when zeroed.
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: `ru` points to valid writable storage for `getrusage`.
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, &raw mut ru) };
    if rc != 0 {
        return 0;
    }
    let raw = u64::try_from(ru.ru_maxrss.max(0)).unwrap_or(0);
    #[cfg(target_os = "macos")]
    {
        raw / 1024
    }
    #[cfg(not(target_os = "macos"))]
    {
        raw
    }
}

fn count_open_fds() -> usize {
    #[cfg(any(
        target_os = "macos",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd"
    ))]
    const FD_DIR: &std::ffi::CStr = c"/dev/fd";
    #[cfg(target_os = "linux")]
    const FD_DIR: &std::ffi::CStr = c"/proc/self/fd";

    // SAFETY: `FD_DIR` is a static valid NUL-terminated path.
    let dir = unsafe { libc::opendir(FD_DIR.as_ptr()) };
    if dir.is_null() {
        return 0;
    }
    let mut count = 0usize;
    loop {
        // SAFETY: `dir` is an open directory stream returned by `opendir`.
        let entry = unsafe { libc::readdir(dir) };
        if entry.is_null() {
            break;
        }
        // SAFETY: `entry` is non-null from `readdir` and `d_name` is NUL-terminated.
        let name = unsafe { std::ffi::CStr::from_ptr((*entry).d_name.as_ptr()) };
        if name != c"." && name != c".." {
            count += 1;
        }
    }
    // SAFETY: `dir` is valid and closed once.
    unsafe { libc::closedir(dir) };
    count.saturating_sub(1)
}

#[cfg(target_os = "macos")]
fn sample_thread_count() -> Option<usize> {
    let info_size = i32::try_from(std::mem::size_of::<libc::proc_taskallinfo>()).ok()?;
    let mut info = std::mem::MaybeUninit::<libc::proc_taskallinfo>::zeroed();
    // SAFETY: `info` is writable for the exact `proc_taskallinfo` byte size.
    let read = unsafe {
        libc::proc_pidinfo(
            std::process::id().cast_signed(),
            libc::PROC_PIDTASKALLINFO,
            0,
            info.as_mut_ptr().cast(),
            info_size,
        )
    };
    if read != info_size {
        return None;
    }
    // SAFETY: `proc_pidinfo` wrote the full struct.
    let info = unsafe { info.assume_init() };
    usize::try_from(info.ptinfo.pti_threadnum).ok()
}

#[cfg(target_os = "linux")]
fn sample_thread_count() -> Option<usize> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("Threads:") {
            return rest.trim().parse().ok();
        }
    }
    None
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn sample_thread_count() -> Option<usize> {
    None
}

fn snap() -> ResourceSnapshot {
    ResourceSnapshot {
        cpu_us: process_cpu_us(),
        max_rss_kib: process_max_rss_kib(),
        fds: count_open_fds(),
        threads: sample_thread_count(),
    }
}

fn fmt_opt_usize(v: Option<usize>) -> String {
    v.map_or_else(|| "na".to_owned(), |n| n.to_string())
}

fn percentiles_us(samples: &mut [u64]) -> (u64, u64, u64, u64) {
    if samples.is_empty() {
        return (0, 0, 0, 0);
    }
    samples.sort_unstable();
    let pick = |pct: usize| -> u64 {
        let idx = (samples.len().saturating_sub(1)) * pct / 100;
        samples[idx]
    };
    (pick(50), pick(95), pick(99), samples[samples.len() - 1])
}

fn env_usize(name: &str, default: usize, min: usize, max: usize) -> usize {
    let val = std::env::var(name)
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(default);
    val.clamp(min, max)
}

// ---------------------------------------------------------------------------
// Leaf route helpers
// ---------------------------------------------------------------------------

fn leaf(route: &str, args: &[Arg]) -> Reply {
    serve(route, args)
        .unwrap_or_else(|| panic!("missing route {route}"))
        .unwrap_or_else(|err| panic!("route {route} failed: {err}"))
}

fn leaf_try(route: &str, args: &[Arg]) -> Result<Reply, LeafError> {
    serve(route, args).unwrap_or_else(|| panic!("missing route {route}"))
}

fn field<'a>(reply: &'a Reply, key: &str) -> Option<&'a Reply> {
    let Reply::Map(entries) = reply else {
        return None;
    };
    entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn field_str<'a>(reply: &'a Reply, key: &str) -> Option<&'a str> {
    match field(reply, key)? {
        Reply::Str(s) => Some(s.as_str()),
        _ => None,
    }
}

fn field_int(reply: &Reply, key: &str) -> Option<i64> {
    match field(reply, key)? {
        Reply::Int(v) => Some(*v),
        _ => None,
    }
}

fn field_bool(reply: &Reply, key: &str) -> Option<bool> {
    match field(reply, key)? {
        Reply::Bool(v) => Some(*v),
        _ => None,
    }
}

fn server_stat(id: i64, key: &str) -> i64 {
    let reply = leaf("http:server_stats", &[Arg::Int(id)]);
    field_int(&reply, key).unwrap_or(-1)
}

fn wait_server_stat_zero(id: i64, key: &str, timeout: Duration) -> (bool, u128) {
    let start = Instant::now();
    while start.elapsed() < timeout {
        if server_stat(id, key) == 0 {
            return (true, start.elapsed().as_millis());
        }
        thread::sleep(Duration::from_millis(5));
    }
    (server_stat(id, key) == 0, start.elapsed().as_millis())
}

fn close_with_rst(stream: TcpStream) {
    let linger = libc::linger {
        l_onoff: 1,
        l_linger: 0,
    };
    // SAFETY: `stream` is a live TCP socket fd and `linger` matches `SO_LINGER`.
    unsafe {
        libc::setsockopt(
            stream.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_LINGER,
            (&raw const linger).cast(),
            u32::try_from(std::mem::size_of::<libc::linger>()).unwrap_or(8),
        );
    }
    drop(stream);
}

fn is_addr_exhausted(err: &std::io::Error) -> bool {
    matches!(
        err.kind(),
        std::io::ErrorKind::AddrInUse | std::io::ErrorKind::AddrNotAvailable
    ) || matches!(
        err.raw_os_error(),
        Some(libc::EADDRINUSE | libc::EADDRNOTAVAIL)
    )
}

// ---------------------------------------------------------------------------
// 1. Logical channels: unfiltered backlog drain (isolates #3940)
// ---------------------------------------------------------------------------

fn run_channel_unfiltered_backlog_drain(items: usize, max_batch: usize) {
    let before = snap();
    let dir = TempDir::new().expect("tempdir");
    let sock = dir.path().join("backlog.sock");
    let sock_str = sock.to_string_lossy().into_owned();

    let _ = leaf(
        "channel:listen",
        &[
            Arg::Str("backlog-srv".into()),
            Arg::Str(sock_str.clone()),
            Arg::Bool(true),
        ],
    );
    let _ = leaf(
        "channel:connect",
        &[Arg::Str("backlog-cli".into()), Arg::Str(sock_str)],
    );

    let Reply::Int(stream_id) = leaf(
        "channel:open",
        &[
            Arg::Str("backlog-cli".into()),
            Arg::Str("@ctrl/backlog:stream".into()),
            Arg::Nil,
        ],
    ) else {
        panic!("expected stream id from channel:open");
    };

    let open_deadline = Instant::now() + Duration::from_secs(5);
    let mut in_id = None;
    while in_id.is_none() && Instant::now() < open_deadline {
        let Reply::List(evs) = leaf("channel:next_events", &[Arg::Int(50), Arg::Int(8)]) else {
            panic!("expected event list");
        };
        for ev in evs {
            if field_str(&ev, "kind") == Some("inbound_open")
                && field_str(&ev, "route") == Some("@ctrl/backlog:stream")
            {
                in_id = field_int(&ev, "in_id");
            }
        }
    }
    let in_id = in_id.expect("did not receive inbound_open");

    let push_start = Instant::now();
    let mut push_errors = 0usize;
    for seq in 0..items {
        let payload = Arg::Int(i64::try_from(seq).expect("seq fits i64"));
        if leaf_try(
            "channel:push_item",
            &[Arg::Int(in_id), payload, Arg::Bool(false)],
        )
        .is_err()
        {
            push_errors += 1;
        }
    }
    let _ = leaf("channel:finish", &[Arg::Int(in_id)]);
    let push_ms = push_start.elapsed().as_millis();

    // Wait briefly so the full unfiltered backlog sits in EventInbox before draining.
    thread::sleep(Duration::from_millis(80));

    let drain_cpu_before = process_cpu_us();
    let drain_start = Instant::now();
    let drain_deadline = drain_start + Duration::from_secs(15);
    let mut batch_latencies_us = Vec::with_capacity((items / max_batch) + 16);
    let mut received = Vec::with_capacity(items);
    let mut saw_done = false;
    let mut empty_polls = 0usize;
    let mut poll_calls = 0usize;
    let mut timed_out = false;
    let mut order_errors = 0usize;
    let batch_arg = Arg::Int(i64::try_from(max_batch).expect("batch fits i64"));

    while received.len() < items || !saw_done {
        if Instant::now() >= drain_deadline {
            timed_out = true;
            break;
        }
        let call_t0 = Instant::now();
        let Reply::List(evs) = leaf("channel:next_events", &[Arg::Int(0), batch_arg.clone()])
        else {
            panic!("expected event list");
        };
        let call_us = u64::try_from(call_t0.elapsed().as_micros()).unwrap_or(u64::MAX);
        poll_calls += 1;
        if evs.is_empty() {
            empty_polls += 1;
            thread::sleep(Duration::from_millis(1));
            continue;
        }
        batch_latencies_us.push(call_us);
        for ev in evs {
            match field_str(&ev, "kind") {
                Some("item") => {
                    if field_int(&ev, "stream_id") == Some(stream_id) {
                        match field_int(&ev, "data") {
                            Some(v) => {
                                let expected = i64::try_from(received.len()).unwrap_or(-1);
                                if v != expected {
                                    order_errors += 1;
                                }
                                received.push(v);
                            }
                            None => order_errors += 1,
                        }
                    }
                }
                Some("done") => {
                    if field_int(&ev, "stream_id") == Some(stream_id) {
                        saw_done = true;
                    }
                }
                _ => {}
            }
        }
    }
    let drain_wall_us = u64::try_from(drain_start.elapsed().as_micros()).unwrap_or(u64::MAX);
    let drain_cpu_us = process_cpu_us().saturating_sub(drain_cpu_before);
    let mid = snap();

    let _ = leaf("channel:close", &[Arg::Int(stream_id)]);
    let _ = leaf("channel:disconnect", &[Arg::Str("backlog-cli".into())]);
    let _ = leaf("channel:stop_listen", &[Arg::Str("backlog-srv".into())]);
    thread::sleep(Duration::from_millis(20));
    let after = snap();
    let (p50, p95, p99, max_us) = percentiles_us(&mut batch_latencies_us);

    eprintln!(
        "CONTROL_METRIC control=channel_unfiltered_backlog_drain items={items} batch={max_batch} \
         received={} saw_done={saw_done} push_errors={push_errors} order_errors={order_errors} \
         timed_out={timed_out} push_ms={push_ms} drain_wall_us={drain_wall_us} \
         drain_cpu_us={drain_cpu_us} poll_calls={poll_calls} empty_polls={empty_polls} \
         batch_p50_us={p50} batch_p95_us={p95} batch_p99_us={p99} batch_max_us={max_us} \
         cpu_total_us={} max_rss_kib={} fds_before={} fds_mid={} fds_after={} \
         threads_before={} threads_mid={} threads_after={}",
        received.len(),
        after.cpu_us.saturating_sub(before.cpu_us),
        after.max_rss_kib,
        before.fds,
        mid.fds,
        after.fds,
        fmt_opt_usize(before.threads),
        fmt_opt_usize(mid.threads),
        fmt_opt_usize(after.threads),
    );

    assert!(!timed_out, "backlog drain timed out at {}", received.len());
    assert_eq!(push_errors, 0);
    assert_eq!(order_errors, 0);
    assert_eq!(received.len(), items);
    assert!(saw_done);
}

#[test]
fn channel_unfiltered_backlog_drain_control() {
    let _guard = lock_control();
    let items = env_usize("CONTROL_CHANNEL_ITEMS", 2048, 64, 32768);
    let batch = env_usize("CONTROL_CHANNEL_BATCH", 8, 1, 256);
    run_channel_unfiltered_backlog_drain(items, batch);
}

#[test]
#[ignore = "opt-in scale sweep for #3940 O(N^2) vs O(N) attribution"]
fn channel_unfiltered_backlog_drain_8k_opt_in() {
    let _guard = lock_control();
    run_channel_unfiltered_backlog_drain(8192, 8);
}

// ---------------------------------------------------------------------------
// 2. Logical channels: sparse read + backpressure RPC non-starvation
// ---------------------------------------------------------------------------

#[test]
fn channel_sparse_read_and_backpressure_control() {
    let _guard = lock_control();
    let before = snap();
    let dir = TempDir::new().expect("tempdir");
    let flood_sock = dir.path().join("flood.sock");
    let rpc_sock = dir.path().join("rpc.sock");
    let flood_str = flood_sock.to_string_lossy().into_owned();
    let rpc_str = rpc_sock.to_string_lossy().into_owned();
    let chunks = env_usize("CONTROL_CHANNEL_FLOOD_CHUNKS", 64, 8, 256);
    let rpcs = env_usize("CONTROL_CHANNEL_RPCS", 16, 1, 128);

    let _ = leaf(
        "channel:listen",
        &[
            Arg::Str("flood-l".into()),
            Arg::Str(flood_str.clone()),
            Arg::Bool(true),
        ],
    );
    let _ = leaf(
        "channel:listen",
        &[
            Arg::Str("rpc-l".into()),
            Arg::Str(rpc_str.clone()),
            Arg::Bool(true),
        ],
    );
    let _ = leaf(
        "channel:connect",
        &[Arg::Str("flood-c".into()), Arg::Str(flood_str)],
    );
    let _ = leaf(
        "channel:connect",
        &[Arg::Str("rpc-c".into()), Arg::Str(rpc_str)],
    );

    let Reply::Int(flood_stream) = leaf(
        "channel:open",
        &[
            Arg::Str("flood-c".into()),
            Arg::Str("@ctrl/flood:in".into()),
            Arg::Nil,
        ],
    ) else {
        panic!("expected flood stream id");
    };

    let open_deadline = Instant::now() + Duration::from_secs(5);
    let mut flood_in_id = None;
    while flood_in_id.is_none() && Instant::now() < open_deadline {
        let Reply::List(evs) = leaf("channel:next_events", &[Arg::Int(50), Arg::Int(8)]) else {
            panic!("expected list");
        };
        for ev in evs {
            if field_str(&ev, "kind") == Some("inbound_open")
                && field_str(&ev, "route") == Some("@ctrl/flood:in")
            {
                flood_in_id = field_int(&ev, "in_id");
            }
        }
    }
    let flood_in_id = flood_in_id.expect("flood inbound_open missing");

    let chunk_bytes = vec![0x5Au8; 16 * 1024];
    let flood_writer = thread::spawn(move || {
        let mut pushed = 0usize;
        for _ in 0..chunks {
            if leaf_try(
                "channel:push_item",
                &[
                    Arg::Int(flood_in_id),
                    Arg::Bytes(chunk_bytes.clone()),
                    Arg::Bool(false),
                ],
            )
            .is_ok()
            {
                pushed += 1;
            }
        }
        let _ = leaf_try("channel:finish", &[Arg::Int(flood_in_id)]);
        pushed
    });

    let rpc_start = Instant::now();
    let rpc_client = thread::spawn(move || {
        let mut latencies = Vec::with_capacity(rpcs);
        let mut ok = 0usize;
        let mut errs = 0usize;
        for i in 0..rpcs {
            let t0 = Instant::now();
            let res = leaf_try(
                "channel:call",
                &[
                    Arg::Str("rpc-c".into()),
                    Arg::Str("@ctrl/rpc:echo".into()),
                    Arg::Int(i64::try_from(i).unwrap_or(0)),
                ],
            );
            let dt = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
            match res {
                Ok(Reply::Int(v)) if v == i64::try_from(i).unwrap_or(-1) => {
                    ok += 1;
                    latencies.push(dt);
                }
                _ => errs += 1,
            }
        }
        (ok, errs, latencies)
    });

    let mut flood_received = 0usize;
    let mut flood_done = false;
    let mut rpcs_served = 0usize;
    let mut timed_out = false;
    let deadline = Instant::now() + Duration::from_secs(10);
    while (flood_received < chunks || !flood_done || rpcs_served < rpcs)
        && Instant::now() < deadline
    {
        let Reply::List(evs) = leaf("channel:next_events", &[Arg::Int(20), Arg::Int(8)]) else {
            panic!("expected list");
        };
        for ev in evs {
            match field_str(&ev, "kind") {
                Some("inbound_open") if field_str(&ev, "route") == Some("@ctrl/rpc:echo") => {
                    if let (Some(in_id), Some(payload)) =
                        (field_int(&ev, "in_id"), field_int(&ev, "data"))
                    {
                        let _ = leaf("channel:reply", &[Arg::Int(in_id), Arg::Int(payload)]);
                        rpcs_served += 1;
                    }
                }
                Some("item") if field_int(&ev, "stream_id") == Some(flood_stream) => {
                    flood_received += 1;
                }
                Some("done") if field_int(&ev, "stream_id") == Some(flood_stream) => {
                    flood_done = true;
                }
                _ => {}
            }
        }
    }
    if flood_received < chunks || !flood_done || rpcs_served < rpcs {
        timed_out = true;
    }

    let pushed = flood_writer.join().expect("flood writer");
    let (rpc_ok, rpc_errs, mut rpc_latencies) = rpc_client.join().expect("rpc client");
    let elapsed_ms = rpc_start.elapsed().as_millis();
    let mid = snap();

    let _ = leaf("channel:close", &[Arg::Int(flood_stream)]);
    let _ = leaf("channel:disconnect", &[Arg::Str("flood-c".into())]);
    let _ = leaf("channel:disconnect", &[Arg::Str("rpc-c".into())]);
    let _ = leaf("channel:stop_listen", &[Arg::Str("flood-l".into())]);
    let _ = leaf("channel:stop_listen", &[Arg::Str("rpc-l".into())]);
    thread::sleep(Duration::from_millis(20));
    let after = snap();
    let (p50, p95, p99, max_us) = percentiles_us(&mut rpc_latencies);

    eprintln!(
        "CONTROL_METRIC control=channel_sparse_read_and_backpressure pushed={pushed} \
         flood_received={flood_received} flood_done={flood_done} rpcs_served={rpcs_served} \
         rpc_ok={rpc_ok} rpc_errs={rpc_errs} timed_out={timed_out} elapsed_ms={elapsed_ms} \
         rpc_p50_us={p50} rpc_p95_us={p95} rpc_p99_us={p99} rpc_max_us={max_us} \
         cpu_total_us={} max_rss_kib={} fds_before={} fds_mid={} fds_after={} \
         threads_before={} threads_mid={} threads_after={}",
        after.cpu_us.saturating_sub(before.cpu_us),
        after.max_rss_kib,
        before.fds,
        mid.fds,
        after.fds,
        fmt_opt_usize(before.threads),
        fmt_opt_usize(mid.threads),
        fmt_opt_usize(after.threads),
    );

    assert!(!timed_out);
    assert_eq!(pushed, chunks);
    assert_eq!(flood_received, chunks);
    assert!(flood_done);
    assert_eq!(rpc_ok, rpcs);
    assert_eq!(rpc_errs, 0);
}

// ---------------------------------------------------------------------------
// 3. Physical sockets + in-flight HTTP client pool
// ---------------------------------------------------------------------------

fn run_http_socket_wave(
    port: u16,
    total_conns: usize,
    senders: usize,
    reset_on_close: bool,
    deadline: Instant,
) -> (usize, usize, usize, usize, Vec<u64>, bool) {
    let next = Arc::new(AtomicUsize::new(0));
    let verified = Arc::new(AtomicUsize::new(0));
    let addr_exhausted = Arc::new(AtomicUsize::new(0));
    let connect_errors = Arc::new(AtomicUsize::new(0));
    let io_errors = Arc::new(AtomicUsize::new(0));
    let budget_stop = Arc::new(AtomicBool::new(false));
    let mut handles = Vec::with_capacity(senders);

    for _ in 0..senders {
        let next = Arc::clone(&next);
        let verified = Arc::clone(&verified);
        let addr_exhausted = Arc::clone(&addr_exhausted);
        let connect_errors = Arc::clone(&connect_errors);
        let io_errors = Arc::clone(&io_errors);
        let budget_stop = Arc::clone(&budget_stop);
        handles.push(thread::spawn(move || {
            let mut lats = Vec::new();
            let mut buf = [0u8; 512];
            loop {
                if Instant::now() >= deadline {
                    budget_stop.store(true, Ordering::Relaxed);
                    break;
                }
                let idx = next.fetch_add(1, Ordering::Relaxed);
                if idx >= total_conns {
                    break;
                }
                let t0 = Instant::now();
                let mut stream = match TcpStream::connect(("127.0.0.1", port)) {
                    Ok(s) => s,
                    Err(err) => {
                        if is_addr_exhausted(&err) {
                            addr_exhausted.fetch_add(1, Ordering::Relaxed);
                        } else {
                            connect_errors.fetch_add(1, Ordering::Relaxed);
                        }
                        continue;
                    }
                };
                let _ = stream.set_nodelay(true);
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                let req = format!(
                    "GET /sock/{idx} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
                );
                if stream.write_all(req.as_bytes()).is_err() {
                    io_errors.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                let mut resp = Vec::with_capacity(128);
                let mut ok = false;
                loop {
                    match stream.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => {
                            resp.extend_from_slice(&buf[..n]);
                            if resp.windows(2).any(|w| w == b"ok")
                                && resp.starts_with(b"HTTP/1.1 200")
                            {
                                ok = true;
                                if reset_on_close {
                                    break;
                                }
                            }
                        }
                        Err(_) => {
                            if !ok {
                                io_errors.fetch_add(1, Ordering::Relaxed);
                            }
                            break;
                        }
                    }
                }
                if ok {
                    verified.fetch_add(1, Ordering::Relaxed);
                    lats.push(u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX));
                }
                if reset_on_close {
                    close_with_rst(stream);
                } else {
                    let _ = stream.shutdown(Shutdown::Both);
                    drop(stream);
                }
            }
            lats
        }));
    }

    let mut all_lats = Vec::with_capacity(total_conns);
    for h in handles {
        all_lats.extend(h.join().expect("socket sender thread"));
    }
    (
        verified.load(Ordering::Relaxed),
        addr_exhausted.load(Ordering::Relaxed),
        connect_errors.load(Ordering::Relaxed),
        io_errors.load(Ordering::Relaxed),
        all_lats,
        budget_stop.load(Ordering::Relaxed),
    )
}

#[test]
fn http_sockets_and_inflight_pool_control() {
    let _guard = lock_control();
    let before = snap();
    let graceful_conns = env_usize("CONTROL_HTTP_GRACEFUL", 128, 8, 2048);
    let rst_conns = env_usize("CONTROL_HTTP_RST", 64, 8, 2048);
    let pool_calls = env_usize("CONTROL_HTTP_POOL_CALLS", 64, 8, 1024);
    let pool_slots = env_usize("CONTROL_HTTP_POOL_SLOTS", 16, 1, 64);

    let Reply::Int(listener_id) = leaf(
        "http:server_bind",
        &[Arg::Map(vec![
            ("host".into(), Arg::Str("127.0.0.1".into())),
            ("port".into(), Arg::Int(0)),
            ("workers".into(), Arg::Int(2)),
        ])],
    ) else {
        panic!("expected listener id");
    };
    let Reply::Int(port_i64) = leaf("http:port", &[Arg::Int(listener_id)]) else {
        panic!("expected port");
    };
    let port = u16::try_from(port_i64).expect("port fits u16");

    let stop_srv = Arc::new(AtomicBool::new(false));
    let served_total = Arc::new(AtomicUsize::new(0));
    let stop_srv_bg = Arc::clone(&stop_srv);
    let served_bg = Arc::clone(&served_total);
    let server_thread = thread::spawn(move || {
        while !stop_srv_bg.load(Ordering::Relaxed) {
            let Ok(Reply::List(evs)) = leaf_try(
                "http:server_next_events",
                &[Arg::Int(listener_id), Arg::Int(10), Arg::Int(64)],
            ) else {
                break;
            };
            for ev in evs {
                if field_str(&ev, "kind") == Some("request")
                    && let Some(req_id) = field_str(&ev, "id")
                {
                    let _ = leaf_try(
                        "http:server_reply",
                        &[
                            Arg::Str(req_id.to_owned()),
                            Arg::Int(200),
                            Arg::Nil,
                            Arg::Str("ok".into()),
                        ],
                    );
                    served_bg.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    });

    // Wave A: graceful physical sockets.
    let (g_ok, g_addr, g_conn, g_io, mut g_lats, g_stop) = run_http_socket_wave(
        port,
        graceful_conns,
        8,
        false,
        Instant::now() + Duration::from_secs(15),
    );
    let (g_settled, g_settle_ms) =
        wait_server_stat_zero(listener_id, "active_conns", Duration::from_secs(3));
    let g_active_after = server_stat(listener_id, "active_conns");
    let g_fds = count_open_fds();

    // Wave B: reset-on-close physical sockets.
    let (r_ok, r_addr, r_conn, r_io, mut r_lats, r_stop) = run_http_socket_wave(
        port,
        rst_conns,
        8,
        true,
        Instant::now() + Duration::from_secs(15),
    );
    let (r_settled, r_settle_ms) =
        wait_server_stat_zero(listener_id, "active_conns", Duration::from_secs(3));
    let r_active_after = server_stat(listener_id, "active_conns");
    let r_resets = server_stat(listener_id, "peer_resets");
    let r_fds = count_open_fds();

    // Wave C: bounded in-flight HTTP client pool requests.
    let Reply::Int(pool_id) = leaf(
        "http:client_open_pool",
        &[Arg::Map(vec![
            (
                "max_total_conns".into(),
                Arg::Int(i64::try_from(pool_slots).unwrap_or(16)),
            ),
            (
                "max_idle_per_host".into(),
                Arg::Int(i64::try_from(pool_slots).unwrap_or(16)),
            ),
            ("max_body_bytes".into(), Arg::Int(4096)),
        ])],
    ) else {
        panic!("expected pool id");
    };
    let mut queue: VecDeque<usize> = (0..pool_calls).collect();
    let mut in_flight: HashMap<i64, Instant> = HashMap::new();
    let mut pool_lats = Vec::with_capacity(pool_calls);
    let mut pool_ok = 0usize;
    let mut pool_errs = 0usize;
    let mut peak_in_flight = 0usize;
    let pool_deadline = Instant::now() + Duration::from_secs(15);
    let mut pool_timed_out = false;

    while pool_ok + pool_errs < pool_calls {
        if Instant::now() >= pool_deadline {
            pool_timed_out = true;
            break;
        }
        while in_flight.len() < pool_slots {
            let Some(i) = queue.pop_front() else {
                break;
            };
            let url = format!("http://127.0.0.1:{port}/pool/{i}");
            match leaf_try(
                "http:client_start",
                &[Arg::Int(pool_id), Arg::Str("GET".into()), Arg::Str(url)],
            ) {
                Ok(Reply::Int(req_id)) => {
                    in_flight.insert(req_id, Instant::now());
                    peak_in_flight = peak_in_flight.max(in_flight.len());
                }
                Ok(_) | Err(_) => pool_errs += 1,
            }
        }
        let Reply::List(evs) = leaf(
            "http:client_next_events",
            &[Arg::Int(pool_id), Arg::Int(20), Arg::Int(32)],
        ) else {
            panic!("expected client event list");
        };
        for ev in evs {
            let kind = field_str(&ev, "kind");
            let req_id = field_int(&ev, "req_id");
            match (kind, req_id) {
                (Some("response"), Some(id)) => {
                    if let Some(t0) = in_flight.remove(&id) {
                        let status_ok = field_int(&ev, "status") == Some(200);
                        let body_ok =
                            matches!(field(&ev, "body"), Some(Reply::Bytes(b)) if b == b"ok");
                        if status_ok && body_ok {
                            pool_lats
                                .push(u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX));
                            pool_ok += 1;
                        } else {
                            pool_errs += 1;
                        }
                    }
                }
                (Some("error"), Some(id)) => {
                    if in_flight.remove(&id).is_some() {
                        pool_errs += 1;
                    }
                }
                _ => {}
            }
        }
    }
    let mid = snap();
    let _ = leaf("http:client_close_pool", &[Arg::Int(pool_id)]);
    let (p_settled, p_settle_ms) =
        wait_server_stat_zero(listener_id, "active_conns", Duration::from_secs(3));
    let final_active = server_stat(listener_id, "active_conns");
    let final_inflight = server_stat(listener_id, "in_flight_reqs");
    let total_accepted = server_stat(listener_id, "total_accepted");
    let total_requests = server_stat(listener_id, "total_requests");
    let emfile_pauses = server_stat(listener_id, "emfile_pauses");

    stop_srv.store(true, Ordering::Relaxed);
    server_thread.join().expect("server thread");
    let _ = leaf("http:stop", &[Arg::Int(listener_id)]);
    thread::sleep(Duration::from_millis(20));
    let after = snap();

    let (gp50, gp95, gp99, gmax) = percentiles_us(&mut g_lats);
    let (rp50, rp95, rp99, rmax) = percentiles_us(&mut r_lats);
    let (pp50, pp95, pp99, pmax) = percentiles_us(&mut pool_lats);

    eprintln!(
        "CONTROL_METRIC control=http_sockets_and_inflight_pool \
         graceful_ok={g_ok}/{graceful_conns} graceful_addr_exh={g_addr} graceful_conn_err={g_conn} \
         graceful_io_err={g_io} graceful_stop={g_stop} graceful_settled={g_settled} \
         graceful_settle_ms={g_settle_ms} graceful_active_after={g_active_after} \
         graceful_p50_us={gp50} graceful_p95_us={gp95} graceful_p99_us={gp99} graceful_max_us={gmax} \
         graceful_fds={g_fds} \
         rst_ok={r_ok}/{rst_conns} rst_addr_exh={r_addr} rst_conn_err={r_conn} rst_io_err={r_io} \
         rst_stop={r_stop} rst_settled={r_settled} rst_settle_ms={r_settle_ms} \
         rst_active_after={r_active_after} peer_resets={r_resets} \
         rst_p50_us={rp50} rst_p95_us={rp95} rst_p99_us={rp99} rst_max_us={rmax} rst_fds={r_fds} \
         pool_ok={pool_ok}/{pool_calls} pool_errs={pool_errs} pool_timed_out={pool_timed_out} \
         peak_in_flight={peak_in_flight} pool_settled={p_settled} pool_settle_ms={p_settle_ms} \
         pool_p50_us={pp50} pool_p95_us={pp95} pool_p99_us={pp99} pool_max_us={pmax} \
         final_active={final_active} final_inflight={final_inflight} \
         total_accepted={total_accepted} total_requests={total_requests} \
         served_total={} emfile_pauses={emfile_pauses} \
         cpu_total_us={} max_rss_kib={} fds_before={} fds_mid={} fds_after={} \
         threads_before={} threads_mid={} threads_after={}",
        served_total.load(Ordering::Relaxed),
        after.cpu_us.saturating_sub(before.cpu_us),
        after.max_rss_kib,
        before.fds,
        mid.fds,
        after.fds,
        fmt_opt_usize(before.threads),
        fmt_opt_usize(mid.threads),
        fmt_opt_usize(after.threads),
    );

    assert!(!g_stop && !r_stop && !pool_timed_out);
    assert_eq!(g_ok, graceful_conns);
    assert_eq!(g_addr, 0);
    assert_eq!(g_conn, 0);
    assert_eq!(r_ok, rst_conns);
    assert_eq!(r_addr, 0);
    assert_eq!(r_conn, 0);
    assert_eq!(pool_ok, pool_calls);
    assert_eq!(pool_errs, 0);
    assert!(g_settled && r_settled && p_settled);
    assert_eq!(final_active, 0);
    assert_eq!(final_inflight, 0);
}

// ---------------------------------------------------------------------------
// 4. Timer implementation #1: HTTP listener header/idle deadlines
// ---------------------------------------------------------------------------

#[test]
fn http_timer_deadline_control() {
    let _guard = lock_control();
    let before = snap();
    let conns = env_usize("CONTROL_HTTP_TIMER_CONNS", 32, 4, 256);
    let header_timeout_ms = 120i64;
    let idle_timeout_ms = 120i64;

    let Reply::Int(listener_id) = leaf(
        "http:server_bind",
        &[Arg::Map(vec![
            ("host".into(), Arg::Str("127.0.0.1".into())),
            ("port".into(), Arg::Int(0)),
            ("workers".into(), Arg::Int(1)),
            ("header_timeout_ms".into(), Arg::Int(header_timeout_ms)),
            ("idle_timeout_ms".into(), Arg::Int(idle_timeout_ms)),
        ])],
    ) else {
        panic!("expected listener id");
    };
    let Reply::Int(port_i64) = leaf("http:port", &[Arg::Int(listener_id)]) else {
        panic!("expected port");
    };
    let port = u16::try_from(port_i64).expect("port fits u16");

    // Half send partial headers (header_timeout_ms); half complete one keep-alive
    // request and then sit idle (idle_timeout_ms).
    let half = conns / 2;
    let start = Instant::now();
    let mut sockets = Vec::with_capacity(conns);
    let mut addr_exhausted = 0usize;
    let mut connect_errors = 0usize;
    for i in 0..conns {
        match TcpStream::connect(("127.0.0.1", port)) {
            Ok(mut s) => {
                let _ = s.set_read_timeout(Some(Duration::from_millis(1500)));
                if i < half {
                    let _ = s.write_all(b"GET /partial HTTP/1.1\r\nHost: 127.0.0.1\r\n");
                } else {
                    let _ = s.write_all(
                        b"GET /keep HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n",
                    );
                }
                sockets.push(s);
            }
            Err(err) => {
                if is_addr_exhausted(&err) {
                    addr_exhausted += 1;
                } else {
                    connect_errors += 1;
                }
            }
        }
    }
    let mut replied = 0usize;
    let target_replies = conns.saturating_sub(half);
    let reply_deadline = Instant::now() + Duration::from_millis(500);
    while replied < target_replies && Instant::now() < reply_deadline {
        let Reply::List(evs) = leaf(
            "http:server_next_events",
            &[Arg::Int(listener_id), Arg::Int(10), Arg::Int(64)],
        ) else {
            panic!("expected server event list");
        };
        for ev in evs {
            if field_str(&ev, "kind") == Some("request")
                && let Some(req_id) = field_str(&ev, "id")
            {
                let _ = leaf(
                    "http:server_reply",
                    &[
                        Arg::Str(req_id.to_owned()),
                        Arg::Int(200),
                        Arg::Nil,
                        Arg::Str("k".into()),
                    ],
                );
                replied += 1;
            }
        }
    }
    let mid = snap();

    let (settled, settle_ms) =
        wait_server_stat_zero(listener_id, "active_conns", Duration::from_secs(3));
    let elapsed_ms = start.elapsed().as_millis();
    let timeouts_header = server_stat(listener_id, "timeouts_header");
    let timeouts_idle = server_stat(listener_id, "timeouts_idle");
    let active_after = server_stat(listener_id, "active_conns");
    drop(sockets);

    let _ = leaf("http:stop", &[Arg::Int(listener_id)]);
    thread::sleep(Duration::from_millis(20));
    let after = snap();

    eprintln!(
        "CONTROL_METRIC control=http_timer_deadline conns={conns} \
         header_timeout_ms={header_timeout_ms} idle_timeout_ms={idle_timeout_ms} \
         addr_exh={addr_exhausted} connect_err={connect_errors} \
         timeouts_header={timeouts_header} timeouts_idle={timeouts_idle} \
         settled={settled} settle_ms={settle_ms} elapsed_ms={elapsed_ms} \
         active_after={active_after} \
         cpu_total_us={} max_rss_kib={} fds_before={} fds_mid={} fds_after={} \
         threads_before={} threads_mid={} threads_after={}",
        after.cpu_us.saturating_sub(before.cpu_us),
        after.max_rss_kib,
        before.fds,
        mid.fds,
        after.fds,
        fmt_opt_usize(before.threads),
        fmt_opt_usize(mid.threads),
        fmt_opt_usize(after.threads),
    );

    assert_eq!(addr_exhausted, 0);
    assert_eq!(connect_errors, 0);
    assert!(settled, "expected timer-expired connections to settle to 0");
    assert_eq!(active_after, 0);
    assert!(
        timeouts_header + timeouts_idle >= i64::try_from(conns).unwrap_or(0),
        "expected header+idle timeouts ({timeouts_header}+{timeouts_idle}) >= {conns}"
    );
}

// ---------------------------------------------------------------------------
// 5. Mesh RPCs: sparse 6-node linear chain, reversed two-hop, splice cleanup
// ---------------------------------------------------------------------------

#[test]
fn mesh_sparse_multihop_and_splice_control() {
    let _guard = lock_control();
    let before = snap();
    let dir = TempDir::new().expect("tempdir");
    let node_count = 6usize;
    let rpcs_per_pair = env_usize("CONTROL_MESH_RPCS_PER_PAIR", 16, 2, 128);

    let mut handles = Vec::with_capacity(node_count);
    let mut socks = Vec::with_capacity(node_count);
    for i in 0..node_count {
        let sock = dir.path().join(format!("m{i}.sock"));
        let sock_str = sock.to_string_lossy().into_owned();
        let node_id = i64::try_from(100 + i).expect("node_id");
        let route = format!("@ctrl/m{i}:echo");
        let Reply::Int(h) = leaf(
            "mesh:start_node",
            &[
                Arg::Int(node_id),
                Arg::Str(sock_str.clone()),
                Arg::Str(route),
            ],
        ) else {
            panic!("expected mesh handle");
        };
        handles.push(h);
        socks.push(sock_str);
    }

    for i in 0..(node_count - 1) {
        let a_id = i64::try_from(100 + i).expect("a_id");
        let b_id = i64::try_from(100 + i + 1).expect("b_id");
        let _ = leaf(
            "mesh:add_link",
            &[
                Arg::Int(handles[i]),
                Arg::Int(b_id),
                Arg::Str(socks[i + 1].clone()),
            ],
        );
        let _ = leaf(
            "mesh:add_link",
            &[
                Arg::Int(handles[i + 1]),
                Arg::Int(a_id),
                Arg::Str(socks[i].clone()),
            ],
        );
    }

    let converge_deadline = Instant::now() + Duration::from_secs(5);
    let mut converged = false;
    while Instant::now() < converge_deadline {
        let mut all_ok = true;
        for (i, &h) in handles.iter().enumerate() {
            let reply = leaf("mesh:routes", &[Arg::Int(h)]);
            let Some(Reply::List(routes)) = field(&reply, "routes") else {
                all_ok = false;
                break;
            };
            let target = if i == 0 {
                "@ctrl/m5:echo"
            } else {
                "@ctrl/m0:echo"
            };
            if !routes.iter().any(|r| field_str(r, "route") == Some(target)) {
                all_ok = false;
                break;
            }
        }
        if all_ok {
            converged = true;
            break;
        }
        thread::sleep(Duration::from_millis(10));
    }
    assert!(
        converged,
        "mesh routes did not converge across 6-node chain"
    );

    // Sparse bidirectional multi-hop pairs including reversed two-hop replies.
    let pairs: &[(usize, usize)] = &[(0, 2), (2, 0), (1, 3), (3, 1), (0, 5), (5, 0)];
    let total_rpcs = pairs.len() * rpcs_per_pair;
    let mut req_sent: HashMap<(usize, i64), (Instant, i64)> = HashMap::with_capacity(total_rpcs);
    let mut next_req_id = 1i64;
    let start = Instant::now();
    for &(src, dst) in pairs {
        let target_route = format!("@ctrl/m{dst}:echo");
        for k in 0..rpcs_per_pair {
            let req_id = next_req_id;
            next_req_id += 1;
            let token = req_id * 17 + i64::try_from(k).unwrap_or(0);
            let _ = leaf(
                "mesh:call_async",
                &[
                    Arg::Int(handles[src]),
                    Arg::Int(req_id),
                    Arg::Str(target_route.clone()),
                    Arg::Int(token),
                ],
            );
            req_sent.insert((src, req_id), (Instant::now(), token));
        }
    }

    let mut completed = 0usize;
    let mut errors = 0usize;
    let mut mismatches = 0usize;
    let mut latencies_us = Vec::with_capacity(total_rpcs);
    let mut timed_out = false;
    let rpc_deadline = Instant::now() + Duration::from_secs(10);

    while completed + errors < total_rpcs {
        if Instant::now() >= rpc_deadline {
            timed_out = true;
            break;
        }
        let mut progressed = false;
        for (idx, &h) in handles.iter().enumerate() {
            let Reply::List(evs) = leaf(
                "mesh:next_events",
                &[Arg::Int(h), Arg::Int(0), Arg::Int(32)],
            ) else {
                panic!("expected mesh event list");
            };
            if !evs.is_empty() {
                progressed = true;
            }
            for ev in evs {
                match field_str(&ev, "kind") {
                    Some("request") => {
                        if let (Some(in_id), Some(payload)) =
                            (field_int(&ev, "in_id"), field_int(&ev, "payload"))
                        {
                            let _ = leaf(
                                "mesh:reply",
                                &[Arg::Int(h), Arg::Int(in_id), Arg::Int(payload)],
                            );
                        }
                    }
                    Some("reply") => {
                        let req_id = field_int(&ev, "req_id").unwrap_or(-1);
                        let ok = field_bool(&ev, "ok").unwrap_or(false);
                        if let Some((t0, expected)) = req_sent.remove(&(idx, req_id)) {
                            if ok {
                                if field_int(&ev, "data") != Some(expected) {
                                    mismatches += 1;
                                }
                                latencies_us.push(
                                    u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX),
                                );
                                completed += 1;
                            } else {
                                errors += 1;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if !progressed {
            thread::sleep(Duration::from_millis(1));
        }
    }
    let elapsed_ms = start.elapsed().as_millis();
    let mid = snap();

    let mut total_transit = 0i64;
    let mut residual_splices = 0i64;
    let mut local_served = 0i64;
    for &h in &handles {
        let stats = leaf("mesh:stats", &[Arg::Int(h)]);
        total_transit += field_int(&stats, "transit_forwarded").unwrap_or(0);
        residual_splices += field_int(&stats, "active_splices").unwrap_or(0);
        local_served += field_int(&stats, "local_served").unwrap_or(0);
    }

    for &h in &handles {
        let _ = leaf("mesh:stop_node", &[Arg::Int(h)]);
    }
    thread::sleep(Duration::from_millis(20));
    let after = snap();
    let (p50, p95, p99, max_us) = percentiles_us(&mut latencies_us);

    eprintln!(
        "CONTROL_METRIC control=mesh_sparse_multihop_and_splice nodes={node_count} \
         total_rpcs={total_rpcs} completed={completed} errors={errors} mismatches={mismatches} \
         timed_out={timed_out} elapsed_ms={elapsed_ms} total_transit={total_transit} \
         local_served={local_served} residual_splices={residual_splices} \
         rpc_p50_us={p50} rpc_p95_us={p95} rpc_p99_us={p99} rpc_max_us={max_us} \
         cpu_total_us={} max_rss_kib={} fds_before={} fds_mid={} fds_after={} \
         threads_before={} threads_mid={} threads_after={}",
        after.cpu_us.saturating_sub(before.cpu_us),
        after.max_rss_kib,
        before.fds,
        mid.fds,
        after.fds,
        fmt_opt_usize(before.threads),
        fmt_opt_usize(mid.threads),
        fmt_opt_usize(after.threads),
    );

    assert!(!timed_out);
    assert_eq!(completed, total_rpcs);
    assert_eq!(errors, 0);
    assert_eq!(mismatches, 0);
    assert!(total_transit > 0);
    assert_eq!(residual_splices, 0);
}

// ---------------------------------------------------------------------------
// 6. Supervised children + timer implementation #2 (process pool deadlines)
// ---------------------------------------------------------------------------

#[test]
fn supervised_children_timers_and_teardown_control() {
    let _guard = lock_control();
    let before = snap();
    let _ = leaf("processus:pool_shutdown", &[Arg::Bool(true)]);
    let barrier_count = env_usize("CONTROL_CHILDREN", 12, 2, 64);
    let tombstone_count = 6usize;

    // Phase A: real short-lived stdin-barrier children.
    let barrier_start = Instant::now();
    let mut barrier_sent: HashMap<String, Instant> = HashMap::with_capacity(barrier_count);
    let mut barrier_bufs: HashMap<String, String> = HashMap::with_capacity(barrier_count);
    for i in 0..barrier_count {
        let id = format!("barrier-{i}");
        let _ = leaf(
            "processus:pool_spawn",
            &[
                Arg::Str(id.clone()),
                Arg::Str("barrier-spec".into()),
                Arg::Strs(vec![
                    "/bin/sh".into(),
                    "-c".into(),
                    "IFS= read -r line; printf '%s\\n' \"$line\"; exit 0".into(),
                ]),
                Arg::Nil,
                Arg::Nil,
                Arg::Int(5000),
                Arg::Int(16384),
                Arg::Int(10000),
            ],
        );
        let token = format!("tok-{i}\n");
        let _ = leaf(
            "processus:pool_send",
            &[Arg::Str(id.clone()), Arg::Str(token)],
        );
        let _ = leaf("processus:pool_eof", &[Arg::Str(id.clone())]);
        barrier_sent.insert(id, Instant::now());
    }

    // Phase B: active sleeping child bounded by timeout_ms = 180 ms.
    let timeout_id = "timeout-child".to_owned();
    let timeout_t0 = Instant::now();
    let _ = leaf(
        "processus:pool_spawn",
        &[
            Arg::Str(timeout_id.clone()),
            Arg::Str("timeout-spec".into()),
            Arg::Strs(vec!["/bin/sh".into(), "-c".into(), "sleep 5".into()]),
            Arg::Nil,
            Arg::Nil,
            Arg::Int(180),
            Arg::Int(4096),
            Arg::Int(10000),
        ],
    );

    // Phase C: unacked exited children with short tombstone_ms = 200 ms.
    for i in 0..tombstone_count {
        let id = format!("tomb-{i}");
        let _ = leaf(
            "processus:pool_spawn",
            &[
                Arg::Str(id),
                Arg::Str("tomb-spec".into()),
                Arg::Strs(vec!["/bin/sh".into(), "-c".into(), "exit 0".into()]),
                Arg::Nil,
                Arg::Nil,
                Arg::Int(5000),
                Arg::Int(4096),
                Arg::Int(200),
            ],
        );
    }

    let mut barrier_ok = 0usize;
    let mut barrier_lats_us = Vec::with_capacity(barrier_count);
    let mut timeout_fired = false;
    let mut timeout_ms_actual = 0u128;
    let mut tomb_exited = 0usize;
    let mut timed_out = false;
    let deadline = Instant::now() + Duration::from_secs(10);

    while barrier_ok < barrier_count || !timeout_fired || tomb_exited < tombstone_count {
        if Instant::now() >= deadline {
            timed_out = true;
            break;
        }
        let Reply::List(evs) = leaf("processus:pool_next_events", &[Arg::Int(20), Arg::Int(64)])
        else {
            panic!("expected pool event list");
        };
        for ev in evs {
            let Some(id) = field_str(&ev, "id").map(str::to_owned) else {
                continue;
            };
            match field_str(&ev, "stream") {
                Some("stdout") => {
                    if let Some(Reply::Bytes(data)) = field(&ev, "data") {
                        barrier_bufs
                            .entry(id)
                            .or_default()
                            .push_str(&String::from_utf8_lossy(data));
                    }
                }
                Some("exit") => {
                    if id == timeout_id {
                        timeout_fired = true;
                        timeout_ms_actual = timeout_t0.elapsed().as_millis();
                        let _ = leaf("processus:pool_ack", &[Arg::Str(id)]);
                    } else if let Some(idx_str) = id.strip_prefix("barrier-") {
                        let expected = format!("tok-{idx_str}");
                        let got = barrier_bufs.get(&id).map_or("", String::as_str);
                        if got.trim() == expected {
                            barrier_ok += 1;
                        }
                        if let Some(t0) = barrier_sent.remove(&id) {
                            barrier_lats_us
                                .push(u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX));
                        }
                        let _ = leaf("processus:pool_ack", &[Arg::Str(id)]);
                    } else if id.starts_with("tomb-") {
                        tomb_exited += 1;
                        // Intentionally do NOT ack — tombstone timer must reap these.
                    }
                }
                _ => {}
            }
        }
    }
    let mid = snap();

    // Wait for tombstone timers to expire and confirm pool_list drops them.
    let tomb_wait_start = Instant::now();
    let mut tomb_remaining = tombstone_count;
    while tomb_wait_start.elapsed() < Duration::from_secs(3) {
        let Reply::List(entries) = leaf("processus:pool_list", &[]) else {
            panic!("expected pool_list");
        };
        tomb_remaining = entries
            .iter()
            .filter(|e| field_str(e, "id").is_some_and(|s| s.starts_with("tomb-")))
            .count();
        if tomb_remaining == 0 {
            break;
        }
        thread::sleep(Duration::from_millis(20));
    }
    let tomb_reap_ms = tomb_wait_start.elapsed().as_millis();
    let _ = leaf("processus:pool_shutdown", &[Arg::Bool(true)]);
    thread::sleep(Duration::from_millis(20));
    let Reply::List(after_list) = leaf("processus:pool_list", &[]) else {
        panic!("expected pool_list");
    };
    let after = snap();
    let (p50, p95, p99, max_us) = percentiles_us(&mut barrier_lats_us);
    let total_ms = barrier_start.elapsed().as_millis();

    eprintln!(
        "CONTROL_METRIC control=supervised_children_timers_and_teardown \
         barrier_ok={barrier_ok}/{barrier_count} timeout_fired={timeout_fired} \
         timeout_ms_actual={timeout_ms_actual} tomb_exited={tomb_exited}/{tombstone_count} \
         tomb_remaining={tomb_remaining} tomb_reap_ms={tomb_reap_ms} \
         residual_entries={} timed_out={timed_out} total_ms={total_ms} \
         barrier_p50_us={p50} barrier_p95_us={p95} barrier_p99_us={p99} barrier_max_us={max_us} \
         cpu_total_us={} max_rss_kib={} fds_before={} fds_mid={} fds_after={} \
         threads_before={} threads_mid={} threads_after={}",
        after_list.len(),
        after.cpu_us.saturating_sub(before.cpu_us),
        after.max_rss_kib,
        before.fds,
        mid.fds,
        after.fds,
        fmt_opt_usize(before.threads),
        fmt_opt_usize(mid.threads),
        fmt_opt_usize(after.threads),
    );

    assert!(!timed_out);
    assert_eq!(barrier_ok, barrier_count);
    assert!(timeout_fired);
    assert_eq!(tomb_exited, tombstone_count);
    assert_eq!(tomb_remaining, 0);
    assert_eq!(after_list.len(), 0);
}
