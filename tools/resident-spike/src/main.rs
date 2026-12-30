// Local macOS/arm64 experiment. Only run trusted fixtures from prepare.
mod image;
use radix::module::driver::{
    normalize_section_text, split_frontmatter, SectionFormat, SectionStream,
};
use std::{
    fs,
    io::{ErrorKind, Read, Write},
    os::{fd::AsRawFd, unix::net::UnixStream},
    time::Instant,
};

const MAX_STREAM_BYTES: usize = 4 * 1024 * 1024;

struct Case {
    path: String,
    entry: faber_rt_clif::Incipit,
    out: String,
    err: Vec<String>,
    diagnostics: String,
    exit: Option<i32>,
}

impl Case {
    fn load(path: &str, imports: &image::Symbols, bytes: &[u8]) -> Result<Self, String> {
        let entry = image::load(bytes, imports)?;
        let src = fs::read_to_string(path).map_err(|e| e.to_string())?;
        let split = split_frontmatter(&src).map_err(|e| e.to_string())?;
        let meta = split
            .frontmatter_text
            .ok_or_else(|| "missing toml frontmatter".to_owned())?;
        let doc = toml::from_str::<toml::Table>(meta).map_err(|e| e.to_string())?;
        let expect = doc.get("case").and_then(|c| c.get("expect"));
        let get = |key: &str| expect.and_then(|e| e.get(key));
        let exit = if get("exit_nonzero").and_then(|e| e.as_bool()) == Some(true) {
            None
        } else {
            let code = get("exit").and_then(|e| e.as_integer()).unwrap_or(0);
            Some(i32::try_from(code).map_err(|_| "exit code out of range")?)
        };
        let err = match get("stderr_contains") {
            None => vec![],
            Some(toml::Value::String(s)) => vec![s.clone()],
            Some(toml::Value::Array(a)) => a
                .iter()
                .map(|s| {
                    s.as_str()
                        .map(str::to_owned)
                        .ok_or_else(|| "non-string stderr_contains item".to_owned())
                })
                .collect::<Result<Vec<_>, _>>()?,
            _ => return Err("unsupported stderr predicate".into()),
        };
        let out = split
            .stream_sections()
            .into_iter()
            .find(|s| s.stream == SectionStream::Stdout && s.format == SectionFormat::Text)
            .map(|s| s.content.to_owned())
            .ok_or_else(|| "missing +++ text stdout section".to_owned())?;
        Ok(Self {
            path: path.into(),
            entry,
            out,
            err,
            diagnostics: String::new(),
            exit,
        })
    }

    fn matches(&self, status: i32, out: &str, err: &str) -> bool {
        status >= 0
            && self.exit.map_or(status != 0, |x| x == status)
            && normalize_section_text(&self.out) == normalize_section_text(out)
            && self.err.iter().all(|s| {
                if radix::module::diagnostics::is_flat_diagnostic_code(s) {
                    self.diagnostics
                        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                        .any(|w| w == s)
                } else {
                    err.contains(s) || self.diagnostics.contains(s)
                }
            })
    }
}

struct Worker {
    pid: i32,
    control: UnixStream,
    out: UnixStream,
    err: UnixStream,
    out_buf: Vec<u8>,
    err_buf: Vec<u8>,
    task: usize,
    start: Instant,
}

fn drain_into(stream: &mut UnixStream, buf: &mut Vec<u8>) {
    let mut chunk = [0_u8; 8192];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                let room = MAX_STREAM_BYTES.saturating_sub(buf.len());
                if room > 0 {
                    buf.extend_from_slice(&chunk[..n.min(room)]);
                }
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) if e.kind() == ErrorKind::WouldBlock => break,
            Err(_) => break,
        }
    }
}

impl Worker {
    fn spawn(cases: &[Case]) -> Self {
        let (control, mut child) = UnixStream::pair().unwrap();
        let (out, o) = UnixStream::pair().unwrap();
        let (err, e) = UnixStream::pair().unwrap();
        // Parent stays single threaded and never enters the Faber runtime.
        let pid = unsafe { libc::fork() };
        assert!(pid >= 0);
        if pid == 0 {
            drop(control);
            unsafe {
                if libc::setpgid(0, 0) != 0
                    || libc::dup2(o.as_raw_fd(), 1) < 0
                    || libc::dup2(e.as_raw_fd(), 2) < 0
                {
                    libc::_exit(125);
                }
            }
            let mut req = [0; 4];
            while child.read_exact(&mut req).is_ok() {
                let id = u32::from_ne_bytes(req);
                if id == u32::MAX {
                    break;
                }
                let code = unsafe { faber_rt_clif::run_program(vec![], cases[id as usize].entry) };
                let _ = std::io::stdout().flush();
                let _ = std::io::stderr().flush();
                if child.write_all(&code.to_ne_bytes()).is_err() {
                    break;
                }
            }
            unsafe { libc::_exit(0) }
        }
        out.set_nonblocking(true).unwrap();
        err.set_nonblocking(true).unwrap();
        Self {
            pid,
            control,
            out,
            err,
            out_buf: Vec::new(),
            err_buf: Vec::new(),
            task: 0,
            start: Instant::now(),
        }
    }

    fn submit(&mut self, i: usize, n: usize) {
        self.out_buf.clear();
        self.err_buf.clear();
        self.task = i;
        self.start = Instant::now();
        self.control
            .write_all(&((i % n) as u32).to_ne_bytes())
            .unwrap();
    }

    fn wait(&self) -> i32 {
        let mut s = 0;
        loop {
            let r = unsafe { libc::waitpid(self.pid, &mut s, 0) };
            if r == self.pid {
                break;
            }
            assert!(
                r < 0 && std::io::Error::last_os_error().kind() == ErrorKind::Interrupted,
                "waitpid failed"
            );
        }
        if libc::WIFEXITED(s) {
            libc::WEXITSTATUS(s)
        } else {
            -libc::WTERMSIG(s)
        }
    }
}

fn main() {
    let start = Instant::now();
    let args: Vec<_> = std::env::args().collect();
    let count: usize = args[1].parse().unwrap();
    let jobs: usize = args[2].parse().unwrap();
    assert!(jobs > 0 && jobs <= 64 && count > 0);
    let imports = faber_rt_clif::runtime_symbols().into_iter().collect();
    let mut cases = vec![];
    let mut missing = 0;
    let resident = args.iter().any(|v| v == "--pipe");
    let mut ingest = std::time::Duration::ZERO;
    for path in fs::read_to_string(&args[3])
        .unwrap()
        .lines()
        .filter(|l| !l.is_empty())
    {
        let mut diagnostics = Vec::new();
        let bytes = if resident {
            let mut size = [0; 8];
            std::io::stdin()
                .read_exact(&mut size)
                .expect("compiler stopped early");
            let len = u64::from_le_bytes(size) as usize;
            assert!(len <= 64 * 1024 * 1024);
            if len == 0 {
                missing += 1;
                continue;
            }
            let mut bytes = vec![0; len];
            std::io::stdin().read_exact(&mut bytes).unwrap();
            std::io::stdin().read_exact(&mut size).unwrap();
            let len = u64::from_le_bytes(size) as usize;
            assert!(len < 16 * 1024 * 1024);
            diagnostics.resize(len, 0);
            std::io::stdin().read_exact(&mut diagnostics).unwrap();
            bytes
        } else {
            let file = format!("target/spike/obj/{}.o", path.replace('/', "_"));
            fs::read(file).unwrap_or_default()
        };
        let t = Instant::now();
        match std::panic::catch_unwind(|| Case::load(path, &imports, &bytes))
            .unwrap_or_else(|_| Err("loader panic".into()))
        {
            Ok(mut c) => {
                c.diagnostics = String::from_utf8_lossy(&diagnostics).into_owned();
                cases.push(c);
            }
            Err(e) => {
                eprintln!("UNAVAILABLE {path}: {e}");
                missing += 1;
            }
        }
        ingest += t.elapsed();
    }
    if resident {
        eprintln!("ingest={ingest:?}");
    }
    if args.iter().any(|v| v == "--inject-failures") {
        unsafe extern "C" fn hang(_: *const std::ffi::c_void) -> i32 {
            loop {
                libc::pause();
            }
        }
        assert!(cases.len() >= 3);
        cases[0].entry = hang;
        cases[1].out.push_str("deliberate mismatch");
    }
    let n = cases.len();
    assert!(n > 0);
    let total = n.checked_mul(count).expect("invocation count overflow");
    let loaded = start.elapsed();
    let mut pool = vec![];
    let mut next = 0;
    for _ in 0..jobs.min(total) {
        let mut w = Worker::spawn(&cases);
        w.submit(next, n);
        pool.push(w);
        next += 1;
    }
    let mut failed = 0;
    let mut lost = 0;
    let mut seen = vec![false; total];
    while !pool.is_empty() {
        let mut fds = Vec::with_capacity(pool.len() * 3);
        for w in &pool {
            for fd in [w.control.as_raw_fd(), w.out.as_raw_fd(), w.err.as_raw_fd()] {
                fds.push(libc::pollfd {
                    fd,
                    events: libc::POLLIN,
                    revents: 0,
                });
            }
        }
        let r = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as _, 100) };
        if r < 0 {
            assert_eq!(
                std::io::Error::last_os_error().kind(),
                ErrorKind::Interrupted
            );
            continue;
        }
        for i in (0..pool.len()).rev() {
            let w = &mut pool[i];
            let base = i * 3;
            if fds[base + 1].revents & (libc::POLLIN | libc::POLLHUP) != 0 {
                drain_into(&mut w.out, &mut w.out_buf);
            }
            if fds[base + 2].revents & (libc::POLLIN | libc::POLLHUP) != 0 {
                drain_into(&mut w.err, &mut w.err_buf);
            }
            if fds[base].revents == 0 {
                if w.start.elapsed().as_secs() < 2 {
                    continue;
                }
                unsafe {
                    libc::kill(-w.pid, libc::SIGKILL);
                    libc::kill(w.pid, libc::SIGKILL);
                }
            }
            let mut reply = [0; 4];
            let dead = w.control.read_exact(&mut reply).is_err();
            let status = if dead {
                lost += 1;
                w.wait()
            } else {
                i32::from_ne_bytes(reply)
            };
            drain_into(&mut w.out, &mut w.out_buf);
            drain_into(&mut w.err, &mut w.err_buf);
            let out = String::from_utf8_lossy(&w.out_buf);
            let err = String::from_utf8_lossy(&w.err_buf);
            let c = &cases[w.task % n];
            assert!(!seen[w.task]);
            seen[w.task] = true;
            if (dead && status == 0) || !c.matches(status, &out, &err) {
                if resident || failed < 12 {
                    eprintln!(
                        "FAIL {} status={status} out={out:?} want={:?} err={err:?}",
                        c.path, c.out
                    );
                }
                failed += 1;
            }
            if next < total {
                if dead {
                    *w = Worker::spawn(&cases);
                }
                w.submit(next, n);
                next += 1;
            } else {
                if !dead {
                    w.control.write_all(&u32::MAX.to_ne_bytes()).unwrap();
                    assert_eq!(w.wait(), 0);
                }
                pool.swap_remove(i);
            }
        }
    }
    assert!(seen.iter().all(|x| *x));
    println!(
        "images={n} unavailable={missing} workers={jobs} cases={total} failed={failed} worker_exits={lost} load={loaded:?} execute={:?}",
        start.elapsed() - loaded
    );
    if failed + missing > 0 {
        std::process::exit(1)
    }
}
