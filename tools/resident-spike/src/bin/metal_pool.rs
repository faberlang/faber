//! Compare scheduling policies with identical resident Metal workers and per-case deadlines.
use std::{
    io::{ErrorKind, Read, Write},
    os::fd::AsRawFd,
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicUsize, Ordering},
    time::{Duration, Instant},
};

fn spawn(list: &str, reps: &str) -> Child {
    Command::new(std::env::current_exe().unwrap().with_file_name("metal"))
        .args([reps, list, "--worker"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap()
}

fn request(child: &mut Child, index: usize, timeout_ms: i32) -> std::io::Result<bool> {
    writeln!(child.stdin.as_mut().unwrap(), "{index}")?;
    let replies = child.stdout.as_mut().unwrap();
    let deadline = Instant::now() + Duration::from_millis(timeout_ms as u64);
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(ErrorKind::TimedOut.into());
        }
        let mut fd = libc::pollfd {
            fd: replies.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        let wait_ms = remaining.as_millis().clamp(1, i32::MAX as u128) as i32;
        // SAFETY: one live pipe descriptor, exclusively owned by this supervisor.
        match unsafe { libc::poll(&mut fd, 1, wait_ms) } {
            0 => return Err(ErrorKind::TimedOut.into()),
            -1 => {
                let err = std::io::Error::last_os_error();
                if err.kind() == ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            _ => break,
        }
    }
    let mut reply = [0];
    replies.read_exact(&mut reply)?;
    match reply[0] {
        0 => Ok(true),
        1 => Ok(false),
        _ => Err(ErrorKind::InvalidData.into()),
    }
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let [_, mode, jobs, reps, list, ms] = args.as_slice() else {
        panic!("metal_pool static|queue workers repetitions list timeout_ms");
    };
    let workers: usize = jobs.parse().unwrap();
    let timeout_ms: i32 = ms.parse().unwrap();
    assert!(matches!(mode.as_str(), "static" | "queue"));
    assert!(workers > 0 && timeout_ms > 0 && reps.parse::<usize>().unwrap() > 0);
    let input = std::fs::read_to_string(list).unwrap();
    let paths: Vec<_> = input.lines().filter(|l| !l.is_empty()).collect();
    assert!(
        !paths.is_empty()
            && paths.iter().collect::<std::collections::HashSet<_>>().len() == paths.len()
    );
    let workers = workers.min(paths.len());
    let next = AtomicUsize::new(workers);
    let start = Instant::now();
    let mut rows = std::thread::scope(|scope| {
        let mut threads = vec![];
        for id in 0..workers {
            let (paths, next) = (&paths, &next);
            threads.push(scope.spawn(move || {
                let mut index = id;
                let mut child = None;
                let mut rows = vec![];
                while index < paths.len() {
                    let t = Instant::now();
                    let worker = child.get_or_insert_with(|| spawn(list, reps));
                    let result = match request(worker, index, timeout_ms) {
                        Ok(true) => "PASS",
                        Ok(false) => "FAIL",
                        Err(e) => {
                            let _ = worker.kill();
                            let status = worker.wait().unwrap();
                            eprintln!("EXIT {} {e} {status}", paths[index]);
                            child = None;
                            "EXIT"
                        }
                    };
                    rows.push((
                        index,
                        id,
                        result,
                        t.elapsed().as_micros(),
                        start.elapsed().as_micros(),
                    ));
                    index = if mode == "queue" {
                        next.fetch_add(1, Ordering::Relaxed)
                    } else {
                        index + workers
                    };
                }
                if let Some(mut worker) = child {
                    drop(worker.stdin.take());
                    assert!(worker.wait().unwrap().success());
                }
                rows
            }));
        }
        threads
            .into_iter()
            .flat_map(|t| t.join().unwrap())
            .collect::<Vec<_>>()
    });
    let wall = start.elapsed().as_micros();
    rows.sort_unstable_by_key(|r| r.0);
    assert_eq!(rows.len(), paths.len());
    let mut passed = 0;
    for (expected, &(index, id, result, cost, done)) in rows.iter().enumerate() {
        assert_eq!(expected, index);
        passed += usize::from(result == "PASS");
        println!("{result}\t{}\t{id}\t{cost}\t{done}", paths[index]);
    }
    let first = rows.iter().map(|r| r.4).min().unwrap();
    eprintln!(
        "SUMMARY mode={mode} total={} passed={passed} first_us={first} wall_us={wall}",
        paths.len()
    );
    if passed != paths.len() {
        std::process::exit(1)
    }
}
